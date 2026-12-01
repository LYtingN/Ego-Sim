"""Align joint ego estimates to a photo mesh and observed planar supports.

All transforms and per-frame support corrections are exported. Horizontal
support is an explicit prior; scale remains monocular unless supplied externally.
"""
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter, binary_fill_holes
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .replay_data import camera_at_times
from .scene_diagnostics import read_npz


def fit_similarity(source, reference):
    """Positive Sim(3), using both camera orientation and translation constraints."""
    R=Rotation.from_matrix(reference[:,:3,:3]@source[:,:3,:3].transpose(0,2,1)).mean().as_matrix()
    x,y=source[:,:3,3],reference[:,:3,3]
    denom=np.sum((x-x.mean(0))**2)
    if denom<1e-5:raise ValueError('Camera anchors do not constrain scale')
    scale=np.sum((x-x.mean(0))@R.T*(y-y.mean(0)))/denom
    if scale<=0:raise ValueError('Inconsistent similarity anchors')
    tr=np.median(y-scale*x@R.T,axis=0)
    def residual(v):
        r=Rotation.from_rotvec(v[:3]).as_matrix();s=np.exp(v[3])
        return np.r_[((s*x@r.T+v[4:]-y)/.05).ravel(),
                     (Rotation.from_matrix(reference[:,:3,:3].transpose(0,2,1)@r@source[:,:3,:3]).as_rotvec()/.1).ravel()]
    opt=least_squares(residual,np.r_[Rotation.from_matrix(R).as_rotvec(),np.log(scale),tr],loss='soft_l1')
    r=Rotation.from_rotvec(opt.x[:3]).as_matrix();s=np.exp(opt.x[3]);tr=opt.x[4:]
    return s,r,tr,np.linalg.norm(s*x@r.T+tr-y,axis=1)


def world_support(world_path, profile):
    import open3d as o3d
    o3d.utility.random.seed(0)
    root=Path(world_path);manifest=json.loads((root/'world.json').read_text());inputs=json.loads((root/'inputs.json').read_text())
    pred=read_npz(Path(inputs['photo_run'])/'predictions.npz');masks=read_npz(inputs['instance_masks'])
    ids=[i for i,k in enumerate(masks['ids']) if str(k).split('_')[0] in profile['support_labels']]
    if not ids:raise ValueError('No segmented support labels in photo observations')
    points=[]
    for i in range(len(pred['pts3d'])):
        mask=cv2.warpPerspective(masks['masks'][i,ids].any(0).astype('uint8'),np.array(manifest['source_to_prediction_pixels'][i]),
                                 pred['pts3d'].shape[2:0:-1],flags=cv2.INTER_NEAREST)>0
        mask &= pred['mask'][i,...,0];points.append(pred['pts3d'][i][mask])
    points=np.concatenate(points);points=points[np.isfinite(points).all(1)]
    cloud=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points[::3]));coeff,ids=cloud.segment_plane(profile['plane_tolerance'],3,1000)
    n=np.array(coeff[:3]);d=coeff[3]
    if pred['camera_poses'][:,:3,3].mean(0)@n+d<0:n=-n;d=-d
    origin=np.median(np.asarray(cloud.points)[ids],0);origin-=n*(origin@n+d)
    x=pred['camera_poses'][0,:3,0].copy();x-=n*(x@n);x/=np.linalg.norm(x)
    W=np.eye(4);W[:3,:3]=np.stack([x,np.cross(n,x),n]);W[:3,3]=-W[:3,:3]@origin
    p=points@W[:3,:3].T+W[:3,3];top=p[np.abs(p[:,2])<profile['plane_tolerance']*2]
    step=profile['support_grid'];lo=top[:,:2].min(0)-step*2;hi=top[:,:2].max(0)+step*2
    shape=np.ceil((hi-lo)/step).astype(int);grid=np.zeros(shape[::-1],np.uint8)
    ij=np.floor((top[:,:2]-lo)/step).astype(int);grid[ij[:,1],ij[:,0]]=1
    grid=cv2.morphologyEx(grid,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    count,labels,stats,_=cv2.connectedComponentsWithStats(grid)
    grid=np.isin(labels,np.flatnonzero((stats[:,cv2.CC_STAT_AREA]>=profile['min_support_area']/step**2)&(np.arange(count)>0))).astype('uint8') if count>1 else grid
    # Fill holes inside each observed footprint, not the L-shaped open corner.
    grid=binary_fill_holes(grid).astype('uint8')
    if not grid.any():raise ValueError('No observed tabletop footprint')
    allp=pred['pts3d'].reshape(-1,3)@W[:3,:3].T+W[:3,3]
    below=allp[np.isfinite(allp).all(1)&(allp[:,2]<-.2)]
    hist,edges=np.histogram(below[:,2],bins=120,range=(-1.4,-.2));z=(edges[:-1]+edges[1:])/2;floor=float(z[np.argmax(hist)])
    floorpts=below[np.abs(below[:,2]-floor)<.04];floorbounds=np.percentile(floorpts[:,:2],[2,98],axis=0)
    return {'world':W,'grid':grid,'origin':lo,'step':step,'floor':floor,'floor_bounds':floorbounds,
            'plane_inlier_fraction':len(ids)/len(cloud.points),'inputs':inputs}


def support_at(support,xy):
    ij=np.floor((np.asarray(xy)-support['origin'])/support['step']).astype(int)
    good=((ij>=0)&(ij<np.array(support['grid'].shape[::-1]))).all(-1)
    safe=np.clip(ij,0,np.array(support['grid'].shape[::-1])-1)
    return good & support['grid'][safe[...,1],safe[...,0]].astype(bool)


def rectangle_cover(grid, min_cells=4):
    """Disjoint maximal rectangles contained in occupancy, preserving open corners."""
    remaining=np.asarray(grid,bool).copy();result=[]
    while remaining.any():
        heights=np.zeros(remaining.shape[1],int);best=(0,None)
        for y,row in enumerate(remaining):
            heights=np.where(row,heights+1,0);stack=[]
            for x,h in enumerate(np.r_[heights,0]):
                start=x
                while stack and stack[-1][1]>h:
                    left,hh=stack.pop();area=hh*(x-left)
                    if area>best[0]:best=(area,(left,y-hh+1,x,y+1))
                    start=left
                if not stack or stack[-1][1]<h:stack.append((start,h))
        if best[0]<min_cells:break
        x0,y0,x1,y1=best[1];result.append(best[1]);remaining[y0:y1,x0:x1]=False
    return result


def align_episode(geometry,anchors,support,profile):
    import open3d as o3d
    geometry=Path(geometry);trajectory=read_npz(geometry/'trajectory.npz');ref=read_npz(Path(anchors)/'camera.npz')
    keep=ref['photo_anchored']&(ref['t']>=trajectory['t'][0])&(ref['t']<=trajectory['t'][-1])
    if keep.sum()<3:raise ValueError('Need at least three verified photo-world camera anchors')
    sample=camera_at_times(trajectory['t'],trajectory['camera_to_world'],ref['t'][keep])
    scale,R,tr,errors=fit_similarity(sample,ref['camera_to_world'][keep]);W=support['world']
    R=W[:3,:3]@R;tr=W[:3,:3]@tr+W[:3,3]
    camera=trajectory['camera_to_world'].astype(float).copy();camera[:,:3,:3]=R@camera[:,:3,:3];camera[:,:3,3]=scale*camera[:,:3,3]@R.T+tr
    raw=camera.copy();heights=[];plane_points=[];frames=[]
    for i,path in enumerate(sorted((geometry/'frames').glob('*.npz'))):
        a=read_npz(path);frames.append(a);hsv=cv2.cvtColor(a['rgb'],cv2.COLOR_RGB2HSV)
        # This selectable appearance gate is a dataset profile, not an assumed universal table color.
        gate=profile['support_color'];mask=(hsv[...,1]<gate['max_saturation'])&(hsv[...,2]>gate['min_value'])
        p=a['pts3d_camera']*scale@camera[i,:3,:3].T+camera[i,:3,3]
        mask &= np.isfinite(p).all(-1)&(np.abs(p[...,2])<profile['max_height_correction'])
        pts=p[mask];best=None
        for _ in range(3):
            if len(pts)<100:break
            cloud=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts[::max(1,len(pts)//6000)]))
            coeff,ids=cloud.segment_plane(.015,3,100)
            if abs(coeff[2])>.9 and len(ids)>200:best=float(np.median(np.asarray(cloud.points)[ids,2]));break
            select=np.ones(len(cloud.points),bool);select[ids]=False;pts=np.asarray(cloud.points)[select]
        heights.append(best if best is not None else np.nan);plane_points.append(len(ids) if best is not None else 0)
    heights=np.array(heights);good=np.isfinite(heights)
    if good.mean()<.5:raise ValueError('Insufficient observed supports for camera height refinement')
    offset=gaussian_filter1d(median_filter(np.interp(trajectory['t'],trajectory['t'][good],heights[good]),size=3),1)
    camera[:,2,3]-=offset
    return {'t':trajectory['t'],'source_frame':trajectory['source_frame_index'],'camera':camera,'camera_raw':raw,'scale':scale,
            'frames':frames,'alignment':{'scale':float(scale),'rotation':R.tolist(),'translation':tr.tolist(),
             'anchor_position_errors':errors.tolist(),'height_corrections':offset.tolist(),'support_plane_points':plane_points,
             'height_refinement':'smoothed RGB-gated pointmap tabletop height; horizontal support prior',
             'measured_scale':False,'independent_ground_truth':False}}
