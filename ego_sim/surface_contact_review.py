"""Independent native mesh and withheld-image review of planned full-hand contact."""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .scene_diagnostics import read_json,write_json,sha256
from .scene_diagnostics import read_npz
from .surface_contact_playback import SurfaceContactPlayback
from .surface_contact_geometry import TriangleSurface


def evaluate(bundle,inp,geometry,gates):
    from .surface_contact import linear_at,rotations_at
    t=bundle['t'];probes=np.sort(np.r_[t,(t[1:]+t[:-1])/2]);p=SurfaceContactPlayback(bundle).sample(probes)
    obj=TriangleSurface(geometry['object_triangles'])
    local=(p['vertices']-p['object_position'][:,None])@p['object_rotation']
    distances=obj.distance(local);patch=bundle['contact_patch_indices'];touch=p['contact']
    try:
        visual=TriangleSurface(geometry['visual_triangles']);visual_distances=visual.distance(local)
        visual_covered=True
    except ValueError:
        visual_distances=np.full_like(distances,np.nan);visual_covered=False
    gaps=np.abs(distances[:,patch]).min(-1).max(-1)
    scene_depth=np.zeros(p['vertices'].shape[:2])
    object_vertices=np.unique(geometry['object_triangles'].reshape(-1,3),axis=0)
    object_world=object_vertices[None]@p['object_rotation'].swapaxes(-1,-2)+p['object_position'][:,None]
    object_scene_depth=0.
    for key,planes in geometry.items():
        if key.startswith('scene_planes_'):
            # Chunk to bound temporary N x 778 x faces memory.
            for start in range(0,len(probes),32):
                v=p['vertices'][start:start+32];d=-(v@planes[:,:3].T+planes[:,3]).max(-1)
                scene_depth[start:start+32]=np.maximum(scene_depth[start:start+32],d)
                ov=object_world[start:start+32]
                object_scene_depth=max(object_scene_depth,float((-(ov@planes[:,:3].T+planes[:,3]).max(-1)).max()))
    playback=np.interp(probes,t,bundle['playback_time_s']);dt=np.diff(playback)
    peak=float((np.linalg.norm(np.diff(p['vertices'],axis=0),axis=-1)/dt[:,None]).max())
    contact_pairs=touch[1:]&touch[:-1]
    local_patch=local[:,patch]
    slip=np.linalg.norm(np.diff(local_patch,axis=0),axis=-1)/dt[:,None,None]
    target=SurfaceContactPlayback(bundle).sample(np.clip(inp['obs_t'],t[0],t[-1]))
    camera=inp['obs_camera'];K=inp['obs_intrinsics']
    xyz=(target['joints']-camera[:,None,:3,3])@camera[:,:3,:3]
    projected=xyz@K.swapaxes(-1,-2);uv=projected[...,:2]/np.maximum(projected[...,2:],1e-8)
    held=inp['obs_valid']&~inp['obs_fit'];error=np.linalg.norm(uv-inp['obs_uv'],axis=-1)
    metric=dict(contact_coverage=float(np.isfinite(p['vertices'][touch]).all((1,2)).mean()),
        contact_gap_p90_m=float(np.quantile(gaps[touch],.9)),contact_gap_max_m=float(gaps[touch].max()),
        max_skin_penetration_m=float(max(0,-distances.min())),max_scene_penetration_m=float(max(0,scene_depth.max())),
        max_skin_speed_m_s=peak,contact_slip_p90_m_s=float(np.quantile(slip[contact_pairs],.9)),
        heldout_image_median_px=float(np.median(error[held])) if held.any() else None,
        heldout_images=int(held.sum()),object_translation_change_max_m=float(np.linalg.norm(bundle['object_position']-bundle['object_original_position'],axis=-1).max()))
    metric.update(max_object_scene_penetration_m=object_scene_depth,
        visual_surface_covered=visual_covered,
        max_visual_skin_penetration_m=float(max(0,-visual_distances.min())) if visual_covered else None,
        visual_contact_gap_p90_m=float(np.quantile(np.abs(visual_distances[:,patch]).min(-1).max(-1)[touch],.9)) if visual_covered else None)
    checks=dict(coverage=metric['contact_coverage']>=1.,contact_gap=metric['contact_gap_p90_m']<=gates['contact_gap_p90_m'],
        object_penetration=metric['max_skin_penetration_m']<=gates['penetration_m'],
        scene_penetration=metric['max_scene_penetration_m']<=gates['penetration_m'],
        speed=metric['max_skin_speed_m_s']<=gates['skin_speed_m_s'],
        slip=metric['contact_slip_p90_m_s']<=gates['slip_p90_m_s'],
        image_evidence=metric['heldout_image_median_px'] is not None and metric['heldout_image_median_px']<=gates['heldout_image_median_px'])
    checks.update(object_scene_penetration=object_scene_depth<=gates['penetration_m'],
        visual_contact=visual_covered and metric['visual_contact_gap_p90_m']<=gates['contact_gap_p90_m'],
        visual_penetration=visual_covered and metric['max_visual_skin_penetration_m']<=gates['penetration_m'])
    if 'contact_patch_weights' in bundle:
        from .joint_contact import mask_iou,object_image_observations
        weights=linear_at(t,bundle['contact_patch_weights'],probes)
        centers=(local[:,patch]*weights[...,None]).sum(2)
        _,normals=obj.closest(centers[touch])
        # Require every opposing region, not just the easiest finger.
        opposition=(-(normals[:,:1]*normals[:,1:]).sum(-1)).min(-1)
        obs=object_image_observations(inp)
        eligible=obs['valid']&~obs['fit']
        object_target=SurfaceContactPlayback(bundle).sample(np.clip(obs['t'],t[0],t[-1]))
        visual_mesh=TriangleSurface(geometry['visual_triangles'])
        object_iou=[]; before_iou=[]
        prior_rot=rotations_at(t,bundle['object_original_rotation'],obs['t'])
        prior_pos=linear_at(t,bundle['object_original_position'],obs['t'])
        for i in np.flatnonzero(eligible):
            for pos,rot,values in [(object_target['object_position'][i],object_target['object_rotation'][i],object_iou),
                                   (prior_pos[i],prior_rot[i],before_iou)]:
                values.append(mask_iou(visual_mesh.vertices@rot.T+pos,visual_mesh.faces,
                    obs['camera'][i],obs['intrinsics'][i],obs['mask'][i],obs['human'][i]))
        metric.update(contact_normal_opposition_p10=float(np.quantile(opposition,.1)),
            heldout_object_iou_median=float(np.median(object_iou)) if object_iou else None,
            baseline_heldout_object_iou_median=float(np.median(before_iou)) if before_iou else None,
            heldout_object_images=len(object_iou),contact_regions=len(patch))
        checks.update(opposed_contact=metric['contact_normal_opposition_p10']>=gates['contact_normal_opposition_p10'],
            object_image_evidence=bool(object_iou) and metric['heldout_object_iou_median']>=gates['heldout_object_iou_median'],
            object_image_no_regression=bool(object_iou) and metric['heldout_object_iou_median']>=metric['baseline_heldout_object_iou_median']-gates['object_iou_regression'])
    return metric,checks,dict(t=probes,contact=touch,contact_gap_m=gaps,penetration_m=np.maximum(-distances,0).max(1))


def render(folder,video,bundle,inp,output,settings):
    import mujoco
    from mjlab.viewer.offscreen_renderer import OffscreenRenderer
    from .simulate import RigidEpisode
    from .hand_visuals import update_hand_meshes
    from .render_camera import update_camera
    from .scene import pose_vector
    from .surface_contact import linear_at
    from .surface_contact_playback import comparison_states
    demo=RigidEpisode(folder);renderer=None;side=int(bundle['side'])
    from .joint_contact import object_image_observations
    obs=object_image_observations(inp) if 'obs_object_valid' in inp else dict(t=inp['obs_t'],
        camera=inp['obs_camera'],intrinsics=inp['obs_intrinsics'],valid=inp['obs_valid'],fit=inp['obs_fit'])
    held=np.flatnonzero(obs['valid']&~obs['fit'])
    held=held[(obs['t'][held]>=bundle['t'][bundle['contact']][0])&(obs['t'][held]<=bundle['t'][bundle['contact']][-1])]
    picks=held[np.unique(np.linspace(0,len(held)-1,min(4,len(held))).round().astype(int))]
    sheet=Image.new('RGB',(1152,max(1,len(picks))*250),'#18232b')
    try:
        m=demo.sim.mj_model
        for g in range(m.ngeom):
            if (m.body(int(m.geom_bodyid[g])).name or '').startswith(('left_','right_')):m.geom_group[g]=4
        view=replace(demo.env.cfg.viewer,width=384,height=224,geom_group=(1,1,1,1,0,1),site_group=(0,)*6)
        renderer=OffscreenRenderer(m,view,demo.scene);renderer.initialize()
        for row,index in enumerate(picks):
            stamp=obs['t'][index];before,after=comparison_states(bundle,[stamp]);frame=int(np.argmin(abs(demo.episode['t']-stamp)))
            matching=np.flatnonzero(np.isclose(inp['obs_t'],stamp,atol=1e-8,rtol=0.))
            if len(matching):
                source=read_npz(Path(video['hand_geometry'])/'frames'/f'{matching[0]:06d}.npz')
                if abs(float(source['t'])-stamp)>1e-8:raise ValueError('Native review source timestamp mismatch')
                rgb=source['rgb']
            else:
                import cv2
                from .motion_reconstruction import padded_transform
                with Image.open(Path(video['object_observations'])/'images'/f'{index:06d}.jpg') as im:rgb=np.array(im.convert('RGB'))
                size=tuple(int(x) for x in obs['mask'].shape[:0:-1])
                rgb=cv2.warpAffine(rgb,padded_transform(rgb.shape[1::-1],size)[:2],size)
            sheet.paste(Image.fromarray(rgb).resize((384,224)),(0,row*250))
            demo.set_tracking(frame,reference=True)
            # The head trajectory may be smoothed independently of image rays.
            # Honor the camera mount and use the exact camera used by metrics.
            head=obs['camera'][index]@np.asarray(demo.cfg.get('camera_from_head',np.eye(4)))
            demo.move_marker('head',head[:3,3],pose_vector(head)[3:])
            for col,state in [(1,before),(2,after)]:
                pose=np.eye(4);pose[:3,:3]=state['object_rotation'][0];pose[:3,3]=state['object_position'][0]
                demo.set_object(pose_vector(pose));demo.sim.forward()
                visual=dict(demo.episode)
                visual['hand_vertices']=linear_at(demo.episode['t'],demo.episode['hand_vertices'],np.array([stamp]))
                visual['hand_vertices'][0,side]=state['vertices'][0]
                update_hand_meshes(renderer,visual,0)
                update_camera(renderer,dict(intrinsics_per_frame=[obs['intrinsics'][index]],image_size=rgb.shape[1::-1]),0)
                renderer.update(demo.sim.data,camera='head/ego')
                sheet.paste(Image.fromarray(renderer.render()),(col*384,row*250))
            ImageDraw.Draw(sheet).text((5,row*250+228),f'{video["id"]} t={stamp:.3f} | RGB / initial hand + can / refined hand + can',fill='white')
    finally:
        if renderer is not None:renderer.close()
        demo.env.close()
    sheet.save(output,quality=93)


def review(request,prepared,fitted,output):
    cfg=read_json(request);s=cfg['surface_contact'];fit=read_json(fitted/'fit.json');scene=Path(fit['scene'])
    output.mkdir(parents=True,exist_ok=False);rows=[];tiles=[]
    videos={v['id']:v for v in cfg['videos']}
    for entry in fit['episodes']:
        identity=entry['id'];folder=scene/identity/'mjlab';dest=output/identity;dest.mkdir()
        bundle=read_npz(folder/'hand-object-trajectory.npz');inp=read_npz(prepared/identity/'input.npz');geometry=read_npz(prepared/identity/'geometry.npz')
        metrics,checks,details=evaluate(bundle,inp,geometry,s['gates'])
        from .contact_objective_audit import audit as audit_objective
        objective_audit=audit_objective(bundle,inp,geometry,s)
        write_json(dest/'objective-audit.json',objective_audit)
        checks['source_preserved']=sha256(folder/'episode.npz')==entry['source_episode_sha256']
        render(folder,videos[identity],bundle,inp,dest/'comparison.jpg',s)
        np.savez_compressed(dest/'geometry-checks.npz',**details)
        row=dict(id=identity,split=videos[identity]['split'],metrics=metrics,checks=checks,automatic_checks_passed=all(checks.values()),
                 comparison_sha256=sha256(dest/'comparison.jpg'),trajectory_sha256=sha256(folder/'hand-object-trajectory.npz'),
                 objective_audit_sha256=sha256(dest/'objective-audit.json'))
        rows.append(row);write_json(dest/'metrics.json',row)
        with Image.open(dest/'comparison.jpg') as im:tiles.append(im.crop((0,0,1152,250)))
        print(json.dumps(row),flush=True)
    sheet=Image.new('RGB',(1152,250*len(rows)))
    for i,im in enumerate(tiles):sheet.paste(im,(0,250*i))
    sheet.save(output/'comparison.jpg',quality=93)
    write_json(output/'review.json',dict(scene=str(scene),episodes=rows,automatic_gates_passed=bool(rows) and all(r['automatic_checks_passed'] for r in rows),
        robot_model_loaded=False,dynamics_steps=0,full_hand_vertices_checked=True,between_sample_states_checked=True,
        source_observations_preserved=all(r['checks']['source_preserved'] for r in rows),
        limitations=['Dense vertex/surface checks are not exact continuous triangle collision proof.',
            'Image targets are video-network estimates; world scale is not measured.',
            'DiffContact adapter is used; the DeepContact prediction network is not loaded.',
            'No force closure, full hand self-collision certification, or robot feasibility claim.'],
        issues=[dict(episode=r['id'],failed=[k for k,v in r['checks'].items() if not v]) for r in rows if not r['automatic_checks_passed']]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['request','prepared','fitted','output']:p.add_argument(n,type=Path)
    review(**vars(p.parse_args()))
