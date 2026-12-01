"""Fit a shared closed cylinder mesh and its motion to segmented RGB evidence.

The cylindrical shape prior completes unseen surfaces. Axial rotation, mass,
friction and monocular metric scale are not measured by silhouette fitting.
"""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image,ImageDraw
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from .primitive_reconstruction import cylinder,mask_contour,silhouette
from .replay_data import camera_at_times
from .scene_diagnostics import read_npz


def observations(episode,paths):
    target=read_npz(Path(paths['targets'])/'masks.npz');rows=[]
    times=target['t'];inside=(times>=episode['t'][0])&(times<=episode['t'][-1])
    cameras=camera_at_times(episode['t'],episode['camera'],times[inside])
    for index,(i,C) in enumerate(zip(np.flatnonzero(inside),cameras)):
        mask=target['masks'][i];visible=target['visible'][i];human=target['human'][i]
        if mask.sum()<20:continue
        frame=episode['frames'][np.abs(episode['t']-times[i]).argmin()];h,w=frame['rgb'].shape[:2];mh,mw=mask.shape
        scale=min(w/mw,h/mh);rw,rh=round(mw*scale),round(mh*scale);padx,pady=(w-rw)//2,(h-rh)//2
        A=np.array([[rw/mw,0,padx+(rw/mw-1)/2],[0,rh/mh,pady+(rh/mh-1)/2],[0,0,1.]])
        K=np.linalg.inv(A)@frame['intrinsics']
        small=cv2.warpPerspective(visible.astype('uint8'),A,(w,h),flags=cv2.INTER_NEAREST)>0
        p=frame['pts3d_camera'][small]*episode['scale'];p=p[np.isfinite(p).all(1)&(p[:,2]>.01)]
        if len(p)<8:continue
        center=np.median(p,axis=0)@C[:3,:3].T+C[:3,3]
        yy,xx=np.nonzero(mask);extent=max(xx.max()-xx.min(),yy.max()-yy.min())
        dist=cv2.distanceTransform((~human).astype('uint8'),cv2.DIST_L2,5)
        gap=float(np.quantile(dist[mask],.1))/max(extent,1)
        allow=cv2.dilate((mask|human).astype('uint8'),np.ones((3,3),np.uint8))
        distance=cv2.distanceTransform(1-allow,cv2.DIST_L2,5)
        contour=mask_contour(mask);away=dist[contour[:,1],contour[:,0]]>3
        rgb=np.asarray(Image.open(Path(paths['observations'])/'images'/f'{i:06d}.png').convert('RGB'))
        rows.append({'index':int(i),'time':float(times[i]),'camera':C,'K':K,'mask':mask,'visible':visible,'human':human,
                     'distance':distance,'contour':contour.astype(float),'contour_unoccluded':away,
                     'center':center,'gap':gap,'extent':extent,'rgb':rgb,'occluded':gap<.15})
    return rows


def residual_shape(row,vertices):
    contour=silhouette(vertices,row['camera'],row['K'],96)
    outside=map_coordinates(row['distance'],[contour[:,1],contour[:,0]],order=1,mode='constant',cval=row.get('outside_image_penalty',60))
    # Fixed-size residual for finite differencing; only visible, non-hand boundaries constrain the reverse direction.
    back=cKDTree(contour).query(row['contour'])[0]*row['contour_unoccluded']
    return np.r_[outside,back]/max(row['extent']*.04,1.)


def fitted_size(all_rows):
    references=[];radii=[];heights=[];initial=[]
    for rows in all_rows:
        for row in rows:
            if row['gap']<.2:break
            yy,xx=np.nonzero(row['mask']);uv=np.array([np.median(xx),np.median(yy),1.]);ray=row['camera'][:3,:3]@np.linalg.solve(row['K'],uv)
            depth=-row['camera'][2,3]/ray[2]
            if depth<=0:continue
            center=row['camera'][:3,3]+depth*ray
            radii.append(depth*(xx.max()-xx.min())/row['K'][0,0]/2)
            heights.append(depth*(yy.max()-yy.min())/row['K'][1,1])
            initial.append(center[:2]);references.append(row)
    if len(references)<3:raise ValueError('Need unoccluded initial resting views to constrain cylinder dimensions')
    r=float(np.median(radii));h=float(np.median(heights))
    def residual(v):
        radius,height=np.exp(v[:2]);base=cylinder(radius,height);values=[]
        for row,xy in zip(references,v[2:].reshape(-1,2)):
            values.extend(residual_shape(row,base+[*xy,height/2]))
        return values
    v=np.r_[np.log([r,h]),np.array(initial).ravel()]
    opt=least_squares(residual,v,bounds=(np.r_[np.log([r/3,h/3]),v[2:]-1],np.r_[np.log([r*3,h*3]),v[2:]+1]),
                      loss='soft_l1',max_nfev=150,diff_step=1e-4)
    radius,height=np.exp(opt.x[:2])
    return radius,height,{'radius':float(radius),'height':float(height),'initial_resting_views':len(references),
                         'silhouette_residual_rms':float(np.sqrt(np.mean(np.array(residual(opt.x))**2))),
                         'prior':'closed circular cylinder; initial unoccluded support contact',
                         'axial_yaw':'unobserved symmetry; canonical zero, not recovered spin','scale_measured':False}


def fit_poses(rows,radius,height,support):
    base=cylinder(radius,height);result=[]
    for row in rows:
        center=row['center'].copy();center[2]=max(center[2]-height*.2,height/2)
        prior=np.r_[center,0.,0.]
        def vertices(v):return base@Rotation.from_rotvec([v[3],v[4],0]).as_matrix().T+v[:3]
        def residual(v):
            return np.r_[residual_shape(row,vertices(v)),(v[:3]-center)/.15,v[3:]/.45]
        opt=least_squares(residual,prior,bounds=(prior-np.array([.6,.6,.5,1.2,1.2]),prior+np.array([.6,.6,.6,1.2,1.2])),
                          loss='soft_l1',max_nfev=120,diff_step=1e-4)
        v=opt.x.copy();R=Rotation.from_rotvec([v[3],v[4],0]).as_matrix();xyz=vertices(v)
        # Fit image evidence first; joint camera/contact refinement below resolves
        # the support-height gauge rather than hiding a bad fit through penetration.
        resting=bool(row['gap']>.2 and abs(xyz[:,2].min())<height)
        if resting:
            def resting_residual(position):return residual_shape(row,base+position)
            position=least_squares(resting_residual,v[:3],loss='soft_l1',max_nfev=60,diff_step=1e-4).x
            v[:3]=position;v[3:]=0;R=np.eye(3);xyz=base+position
        # RGB segmentation can drift off the can. Reject inconsistent silhouettes and flat table patches.
        poly=silhouette(xyz,row['camera'],row['K'],96);raster=np.zeros_like(row['mask'],np.uint8);cv2.fillPoly(raster,[np.rint(poly).astype(int)],1)
        allowed=~row['human'];intersection=(raster.astype(bool)&row['mask']&allowed).sum();union=((raster.astype(bool)|row['mask'])&allowed).sum()
        iou=float(intersection/max(union,1));quality=bool(iou>=.72)
        pose=np.eye(4);pose[:3,:3]=R;pose[:3,3]=v[:3]
        result.append({**row,'pose':pose,'iou':iou,'accepted':quality,'resting':resting,
                       'fit_error_px':float(np.sqrt(np.mean(residual_shape(row,xyz)**2)))*max(row['extent']*.04,1.)})
    # A stationary released can cannot teleport to a different image patch.
    resting=[i for i,r in enumerate(result) if r['resting'] and r['accepted']]
    for a,b in zip(resting,resting[1:]):
        if b==a+1 and np.linalg.norm(result[b]['pose'][:3,3]-result[a]['pose'][:3,3])>radius*5:
            result[b]['accepted']=False;result[b]['rejection']='stationary support motion inconsistent'
    return release_identity_gate(result,radius)


def release_identity_gate(result,radius):
    """Quasi-static manipulation prior; rejects unsupported post-release identity changes."""
    # After a confirmed release, reacquisition needs two consecutive consistent
    # observations. A single late mask on a passing hand must not change identity.
    held_seen=False;rest_count=0;released=False;lost=False;last_trusted=None
    for i,row in enumerate(result):
        if row['accepted'] and not row['resting']:held_seen=True
        rest_count=rest_count+1 if row['accepted'] and row['resting'] else 0
        released |= held_seen and rest_count>=3
        if released and row['accepted'] and not row['resting'] and row['gap']>.2:
            row['accepted']=False;row['rejection']='movement without contact after confirmed release'
        if released and not row['accepted']:lost=True
        if lost and row['accepted']:
            next_ok=i+1<len(result) and result[i+1]['accepted']
            close=last_trusted is not None and np.linalg.norm(row['pose'][:3,3]-last_trusted)<radius*5
            if not (next_ok and close):
                row['accepted']=False;row['rejection']='unconfirmed reacquisition after release'
            else:lost=False
        if row['accepted']:last_trusted=row['pose'][:3,3].copy()
    return result


def mesh(radius,height,segments=64):
    if segments<8 or radius<=0 or height<=0:raise ValueError("Cylinder needs positive dimensions and at least eight segments")
    angle=np.arange(segments)*2*np.pi/segments
    ring=np.column_stack([radius*np.cos(angle),radius*np.sin(angle)])
    vertices=np.concatenate([np.column_stack([ring,np.full(segments,z)]) for z in [-height/2,height/2]])
    faces=[]
    for i in range(1,segments-1):faces.extend([[0,i+1,i],[segments,segments+i,segments+i+1]])
    for i in range(segments):
        j=(i+1)%segments;faces.extend([[i,j,segments+i],[j,segments+j,segments+i]])
    return vertices,np.array(faces,np.int32)


def texture_mesh(radius,height,episodes,output):
    import trimesh
    vertices,faces=mesh(radius,height);tri=vertices[faces];centers=tri.mean(1);normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);normals/=np.linalg.norm(normals,axis=1,keepdims=True)
    candidates=[row for rows in episodes for row in rows if row['accepted']]
    best=np.full(len(faces),-np.inf);chosen=np.full(len(faces),-1);projections={}
    for i,row in enumerate(candidates):
        pose=row['pose'];C=row['camera'];pc=((vertices@pose[:3,:3].T+pose[:3,3])-C[:3,3])@C[:3,:3]
        p=pc@row['K'].T;uv=p[:,:2]/p[:,2:];tuv=uv[faces];pixel=np.rint(tuv.mean(1)).astype(int)
        h,w=row['mask'].shape
        valid=(pixel[:,0]>=0)&(pixel[:,0]<w)&(pixel[:,1]>=0)&(pixel[:,1]<h)&(pc[faces,2]>.01).all(1)
        safe=np.clip(pixel,[0,0],[w-1,h-1]);valid &= row['visible'][safe[:,1],safe[:,0]]
        view=(C[:3,3]-pose[:3,3])@pose[:3,:3]-centers;distance=np.linalg.norm(view,axis=1);cos=np.sum(normals*view,1)/distance
        score=cos*row['K'][0,0]/distance;valid &= cos>.15
        update=valid&(score>best);best[update]=score[update];chosen[update]=i;projections[i]=uv
    # Compact crops form a reusable texture atlas, with a neutral patch for unseen faces.
    used=np.unique(chosen[chosen>=0]);tiles=[];boxes={};offsets={};x=32
    for i in used:
        yy,xx=np.nonzero(candidates[i]['mask']);box=[max(0,xx.min()-4),max(0,yy.min()-4),min(candidates[i]['rgb'].shape[1],xx.max()+5),min(candidates[i]['rgb'].shape[0],yy.max()+5)]
        crop=candidates[i]['rgb'][box[1]:box[3],box[0]:box[2]];tiles.append((i,crop));boxes[i]=box;offsets[i]=x;x+=crop.shape[1]+2
    H=max([32]+[tile.shape[0] for _,tile in tiles]);atlas=np.full((H,x,3),[170,170,160],np.uint8)
    for i,tile in tiles:atlas[:tile.shape[0],offsets[i]:offsets[i]+tile.shape[1]]=tile
    uv=np.empty((len(faces),3,2))
    for fi,i in enumerate(chosen):
        if i<0:uv[fi]=[16/x,1-16/H]
        else:
            p=projections[i][faces[fi]]-np.array(boxes[i][:2])+[offsets[i],0];uv[fi]=np.stack([p[:,0]/x,1-p[:,1]/H],1)
    values={'vertices':tri.reshape(-1,3).astype('float32'),'faces':np.arange(len(faces)*3).reshape(-1,3).astype('int32'),
            'uv':uv.reshape(-1,2).astype('float32'),'texture':atlas,'collision_vertices_0':vertices.astype('float32'),'collision_faces_0':faces}
    np.savez_compressed(output,**values)
    visual=trimesh.visual.texture.TextureVisuals(uv=values['uv'],image=Image.fromarray(atlas))
    trimesh.Trimesh(values['vertices'],values['faces'],visual=visual,process=False).export(str(Path(output).with_suffix('.glb')))
    return {'faces':len(faces),'textured_faces':int((chosen>=0).sum()),'unseen_faces':int((chosen<0).sum()),'watertight_collision':bool(trimesh.Trimesh(vertices,faces,process=False).is_watertight)}


def review(rows,radius,height,path):
    picks=np.unique(np.linspace(0,len(rows)-1,min(12,len(rows))).round().astype(int));canvas=Image.new('RGB',(1280,3*205),'#171717');base=cylinder(radius,height)
    for cell,i in enumerate(picks):
        row=rows[i];rgb=row['rgb'].copy();xyz=base@row['pose'][:3,:3].T+row['pose'][:3,3];poly=silhouette(xyz,row['camera'],row['K'])
        cv2.polylines(rgb,[np.rint(poly).astype(int)],True,(0,240,0) if row['accepted'] else (255,0,0),2,cv2.LINE_AA)
        im=Image.fromarray(rgb).resize((320,180));x,y=cell%4*320,cell//4*205;canvas.paste(im,(x,y))
        ImageDraw.Draw(canvas).text((x+5,y+182),f"{row['time']:.2f}s IoU={row['iou']:.2f} {'rest' if row['resting'] else 'moving'}",fill='white')
    canvas.save(path)


def constrain_support(episode,rows,support,radius,height,max_shift=.3,static_validator=None):
    """Jointly stabilize resting object and camera with an explicit contact prior.

A joint camera/object shift preserves object reprojection and therefore cannot
validate world placement. Applying a proposal requires an independent static
scene validator; without it this function diagnoses the conflict and changes
no pose. Only consecutive unoccluded, near-support observations qualify.
"""
    from scipy.ndimage import distance_transform_edt
    margin=radius+.006;inside=distance_transform_edt(support['grid']) * support['step']>=margin
    yy,xx=np.nonzero(inside)
    if not len(xx):raise ValueError('Observed support cannot contain the fitted object footprint')
    xy=np.stack([xx+.5,yy+.5],1)*support['step']+support['origin'];tree=cKDTree(xy)
    groups=[];group=[]
    for i,row in enumerate(rows):
        if row['accepted'] and row['resting']:
            if group and row['time']-rows[group[-1]]['time']>1.5:groups.append(group);group=[]
            group.append(i)
        elif group:groups.append(group);group=[]
    if group:groups.append(group)
    keys=[];offsets=[];reports=[]
    for group in groups:
        if len(group)<2:continue
        locations=np.array([rows[i]['pose'][:3,3] for i in group]);median=np.median(locations,0)
        distance,index=tree.query(median[:2]);target=np.r_[xy[index],height/2]
        corrections=target-locations
        if np.linalg.norm(corrections,axis=1).max()>max_shift:
            reports.append({'indices':group,'accepted':False,'reason':'required correction exceeds configured bound'});continue
        assessment=(static_validator(episode,[rows[i] for i in group],target,corrections)
                    if static_validator is not None else {'accepted':False,'uses_static_scene_evidence':False,
                    'reason':'camera/object joint translation is unobservable from object silhouette alone'})
        accepted=bool(assessment.get('accepted') and assessment.get('uses_static_scene_evidence'))
        reports.append({'indices':group,'accepted':accepted,'position':target.tolist(),
                        'maximum_camera_correction':float(np.linalg.norm(corrections,axis=1).max()),
                        'static_scene_validation':assessment})
        if accepted:
            for i,delta in zip(group,corrections):keys.append(rows[i]['time']);offsets.append(delta)
    if not keys:return {'groups':reports,'applied':False,'placement_validated':False,
                        'reason':'No independently verified camera/support correction'}
    keys=np.array(keys);offsets=np.array(offsets)
    correction=np.stack([np.interp(episode['t'],keys,offsets[:,k]) for k in range(3)],1)
    episode['camera_before_contact']=episode['camera'].copy();episode['camera'][:,:3,3]+=correction
    for row in rows:
        delta=np.array([np.interp(row['time'],keys,offsets[:,k]) for k in range(3)])
        row['pose_before_contact']=row['pose'].copy();row['pose'][:3,3]+=delta
        row['camera'][:3,3]+=delta;row['support_correction']=delta
    return {'groups':reports,'applied':True,'placement_validated':True,'camera_corrections':correction.tolist(),
            'method':'joint translation gauge correction using stationary release/initial-rest and support containment priors',
            'observed_contact_force':False,'max_allowed_shift':max_shift}
