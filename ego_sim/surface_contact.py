"""Versioned, scene-independent full-surface hand/object trajectory refinement.

Three allowlisted stages: prepare native geometry/evidence, optimize whole clips,
and independently review. Original episodes and MANO observations stay immutable.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, Slerp

from .scene_diagnostics import read_json, write_json, sha256
from .scene_diagnostics import read_npz


def source_files(cfg):
    s = cfg['surface_contact']
    paths = {Path(s['events']), Path(s['mano']), Path(s['contactopt_provenance']), Path(s['contactopt_license'])}
    paths.update((Path(s['dexagent_root'])/'tool_library/common').glob('*.py'))
    if s.get('review_existing_run'):
        from .scene_workflow import file_hashes
        root=Path(s['review_existing_run']);state=read_json(root/'workflow.json')
        paths.add(root/'request.json')
        for op in ['surface_contact.prepare','surface_contact.fit']:
            folder=root/state['steps'][op][-1]['output']
            paths.update(folder/name for name in file_hashes(folder))
        paths.update(root/'source-snapshot'/name for name in file_hashes(root/'source-snapshot'))
    for v in cfg['videos']:
        if v['id'] not in s['episodes']:
            continue
        paths.update(Path(v['hand_geometry']).glob('frames/*.npz'))
        paths.add(Path(v['hand_geometry'])/'inference.json')
        paths.update(Path(v['hand_decoded'])/n for n in ['hands.npz', 'hands.json'])
        if s.get('joint_fit'):
            paths.add(Path(v['object_observations'])/'masks.npz')
            paths.update((Path(v['object_observations'])/'images').glob('*.jpg'))
    return paths


def compatible_review_cache(previous,current):
    def scientific(cfg):
        return dict(baseline=cfg['baseline_scene'],videos=cfg['videos'],
            settings={k:v for k,v in cfg['surface_contact'].items() if k!='review_existing_run'})
    return scientific(previous)==scientific(current)


def reuse_for_review(cfg,operation,output):
    """Recheck the exact frozen candidate; this does not run the new fitter."""
    from .scene_workflow import inspect,current_step,file_hashes
    root=Path(cfg['surface_contact']['review_existing_run'])
    if not compatible_review_cache(read_json(root/'request.json'),cfg):
        raise ValueError('Review reuse requires identical scientific settings, inputs and gates')
    status=inspect(root)
    if next(r['status'] for r in status['steps'] if r['operation']==operation)!='complete':
        raise ValueError('Cannot recheck an incomplete or stale candidate')
    state=read_json(root/'workflow.json');record=current_step(state,operation);source=root/record['output']
    # verify_sources and dependency hashes are checked by inspect; retain the
    # originating code hashes rather than claiming a fit with the new code.
    output.mkdir(parents=True,exist_ok=False)
    for p in source.iterdir():(output/p.name).symlink_to(p.resolve(),target_is_directory=p.is_dir())
    write_json(output/'review-reuse.json',dict(source=str(source.resolve()),
        verified_artifacts_sha256=file_hashes(source),original_code_sha256=state['code_sha256'],
        optimization_rerun=False,scientific_settings_unchanged=True))


def rotations_at(t, rotations, query):
    good = np.isfinite(rotations).all(tuple(range(1, rotations.ndim)))
    if not good.any():
        raise ValueError('No supported MANO rotation prior')
    if good.sum() == 1:
        return np.broadcast_to(rotations[good][0], (len(query), *rotations.shape[1:])).copy()
    r = rotations[good].reshape(good.sum(), -1, 3, 3)
    clipped = np.clip(query, t[good][0], t[good][-1])
    return np.stack([Slerp(t[good], Rotation.from_matrix(r[:, j]))(clipped).as_matrix()
                     for j in range(r.shape[1])], 1).reshape(len(query), *rotations.shape[1:])


def linear_at(t, values, query):
    flat = values.reshape(len(t), -1)
    return np.stack([np.interp(query, t, flat[:, j]) for j in range(flat.shape[1])], -1).reshape(len(query), *values.shape[1:])


def source_contact_probability(frame, inference, acting_hand):
    """Select raw contact evidence by name, independently of decoded hand order."""
    order=inference.get('hand_order')
    if not isinstance(order,list) or len(order)!=2 or set(order)!={'left','right'}:
        raise ValueError('Raw contact evidence requires an explicit left/right hand_order')
    if acting_hand not in order:raise ValueError('Unknown acting hand')
    probability=np.asarray(frame.get('contact_probability',np.zeros((2,778))))
    if probability.shape!=(2,778):raise ValueError('Expected contact probabilities for two MANO hands')
    return probability[order.index(acting_hand)]


def native_geometry(folder, prefixes, dexagent_root):
    import mujoco
    from scipy.spatial import ConvexHull
    from .simulate import RigidEpisode
    sys.path.insert(0, str(dexagent_root))
    from tool_library.common.meshexport import geom_trimesh
    demo = RigidEpisode(folder)
    try:
        m = demo.sim.mj_model
        d = mujoco.MjData(m)
        d.qpos[:] = demo.sim.data.qpos[0].cpu().numpy()
        mujoco.mj_forward(m, d)
        triangles = []; visual = []; planes = []; bounds = []
        for g in range(m.ngeom):
            name = m.geom(g).name or ''
            obj = name.startswith('object/')
            static = any(name.startswith(p) for p in prefixes)
            collision = bool(m.geom_contype[g] or m.geom_conaffinity[g])
            if not obj and not (static and collision):
                continue
            mesh = geom_trimesh(m, g)
            if mesh is None:
                raise ValueError('Unsupported native geometry: '+name)
            xyz = np.asarray(mesh.vertices) @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            if obj:
                body = int(m.geom_bodyid[g])
                xyz = (xyz-d.xpos[body]) @ d.xmat[body].reshape(3, 3)
                (triangles if collision else visual).append(xyz[np.asarray(mesh.faces)])
            else:
                planes.append(ConvexHull(xyz).equations)
                bounds.append(np.stack([xyz.min(0), xyz.max(0)]))
        if not triangles:
            raise ValueError('Native object collision mesh required')
        return dict(object_triangles=np.concatenate(triangles),
                    visual_triangles=np.concatenate(visual) if visual else np.concatenate(triangles),
                    **{f'scene_planes_{i}': p for i, p in enumerate(planes)},
                    scene_bounds=np.asarray(bounds))
    finally:
        demo.env.close()


def prepare(request, output):
    from PIL import Image, ImageDraw
    from .task_playback import TaskPlayback
    cfg = read_json(request); s = cfg['surface_contact']; base = Path(cfg['baseline_scene'])
    if s.get('review_existing_run'):
        reuse_for_review(cfg,'surface_contact.prepare',output);return
    events = {x['id']: x for x in read_json(s['events'])['episodes']}
    output.mkdir(parents=True, exist_ok=False); rows = []
    for video in cfg['videos']:
        identity = video['id']
        if identity not in s['episodes']: continue
        folder = base/identity/'mjlab'; dest = output/identity; dest.mkdir()
        data = read_npz(folder/'episode.npz'); hand = read_npz(folder/'full-hand.npz')
        event = events[identity]; side = ['left', 'right'].index(event['acting_hand'])
        source = read_npz(Path(video['hand_decoded'])/'hands.npz')
        inference = read_json(Path(video['hand_geometry'])/'inference.json')
        if inference['source_sha256'] != sha256(video['path']): raise ValueError('Wrong source video cache')
        t = np.linspace(data['t'][0], data['t'][-1], int(np.ceil((data['t'][-1]-data['t'][0])*s['sample_hz']))+1)
        task = TaskPlayback(read_npz(folder/'task-trajectory.npz')).sample(t)
        cameras = np.tile(np.eye(4), (len(t), 1, 1))
        cameras[:, :3, :3] = rotations_at(data['t'], data['camera'][:, :3, :3], t)
        cameras[:, :3, 3] = linear_at(data['t'], data['camera'][:, :3, 3], t)
        r = np.concatenate([hand['wrist_rotmat'][:, side, None], hand['finger_local_rotmat'][:, side]], 1)
        rotations = rotations_at(hand['t'], r, t)
        # Keep root-to-palm orientation from the video; move the entire hand to
        # the planned wrist rather than moving only its displayed wrist marker.
        palm_source=np.full((len(hand['t']),3,3),np.nan)
        palm_valid=np.isfinite(hand['palm_quat_wxyz'][:,side]).all(1)
        palm_source[palm_valid]=Rotation.from_quat(hand['palm_quat_wxyz'][palm_valid,side],scalar_first=True).as_matrix()
        palm = rotations_at(hand['t'], palm_source, t)
        task_r = Rotation.from_quat(task['task_quat_wxyz'], scalar_first=True).as_matrix()
        wrist=task['planned_wrist_position']
        if s.get('orientation_prior','planned')=='planned':
            rotations[:, 0] = task_r @ palm.swapaxes(-1, -2) @ rotations[:, 0]
        elif s['orientation_prior']=='video':
            import torch
            import smplx
            from .contact_articulation import mano_world
            torch.set_num_threads(s['threads'])
            layer=smplx.MANOLayer(str(Path(s['mano']).parent),is_rhand=True,use_pca=False).eval()
            with torch.no_grad():
                offsets,_=mano_world(layer,torch.tensor(rotations,dtype=torch.float32),
                    torch.tensor(np.tile(hand['shape_betas'][side],(len(t),1)),dtype=torch.float32),
                    torch.zeros((len(t),3)),float(hand['inherited_scale']),side)
            # The task grasp centre is not a wrist. Recompute its offset from
            # the video articulation instead of imposing a fixed palm frame.
            wrist=task['task_position']-offsets[:,[4,8]].mean(1).numpy()
        else:
            raise ValueError('orientation_prior must be planned or video')
        interval = event['contact_certain_interval_s']
        contact = (t >= interval[0]) & (t <= interval[1])
        spans = event['events']
        weight = np.interp(t, [spans['first_contact']['time_interval_s'][0], interval[0], interval[1], spans['release']['time_interval_s'][1]], [0.,1.,1.,0.])
        obs_t = source['t']; obs_camera = source['hands_camera'][:, side]
        p = np.einsum('nkj,nij->nki', obs_camera, source['intrinsics'])
        uv = p[..., :2]/np.maximum(p[..., 2:], 1e-8)
        from .camera_intrinsics_refinement import projection_intrinsics_at
        projection_K=projection_intrinsics_at(data,source['intrinsics'],obs_t)
        uv_valid = source['valid'][:, side] & np.isfinite(uv).all((1, 2)) & (obs_camera[..., 2] > 0).all(1)
        cp = []; images = []; source_hashes = []
        for i in range(len(obs_t)):
            path = Path(video['hand_geometry'])/'frames'/f'{i:06d}.npz'; g = read_npz(path)
            cp.append(source_contact_probability(g,inference,event['acting_hand']))
            source_hashes.append(sha256(path))
            if i in np.linspace(0, len(obs_t)-1, 8).round().astype(int):
                tile = Image.new('RGB', (384, 250), '#18232b'); tile.paste(Image.fromarray(g['rgb']).resize((384, 224)))
                ImageDraw.Draw(tile).text((4, 228), f'{identity} t={obs_t[i]:.3f}', fill='white'); images.append(tile)
        sheet = Image.new('RGB', (384*4, 250*2), '#18232b')
        for i, image in enumerate(images): sheet.paste(image, ((i%4)*384, (i//4)*250))
        sheet.save(dest/'source.jpg', quality=92)
        # Source image projections are camera-frame network estimates, never
        # the downstream, world-registered 3-D reference projected onto itself.
        obs_cameras = np.tile(np.eye(4), (len(obs_t),1,1))
        obs_cameras[:, :3, :3] = rotations_at(data['t'], data['camera'][:, :3, :3], obs_t)
        obs_cameras[:, :3, 3] = linear_at(data['t'], data['camera'][:, :3, 3], obs_t)
        extra = {}
        obs_fit = np.arange(len(obs_t)) % s['heldout_every'] != s['heldout_offset']
        if s.get('joint_fit'):
            from .joint_contact import object_evidence
            masks = read_npz(Path(video['object_observations'])/'masks.npz')
            size = tuple(int(x) for x in g['rgb'].shape[1::-1])
            valid_cp = uv_valid & obs_fit
            if valid_cp.sum()<2: raise ValueError('Insufficient fitted video contact priors')
            extra.update(object_evidence(masks,obs_t,source['intrinsics'],data,size,interval,s))
            extra['contact_probability_time']=linear_at(obs_t[valid_cp],np.asarray(cp)[valid_cp],t)
        np.savez_compressed(dest/'input.npz', t=t, object_position=task['object_position'],
            object_rotation=Rotation.from_quat(task['object_quat_wxyz'], scalar_first=True).as_matrix(),
            wrist=wrist, rotations=rotations, betas=hand['shape_betas'][side],
            scale=hand['inherited_scale'], side=side, faces=data['hand_faces'][side], contact=contact, weight=weight,
            cameras=cameras, obs_t=obs_t, obs_uv=uv, obs_valid=uv_valid,
            obs_intrinsics=projection_K, obs_camera=obs_cameras,
            obs_fit=obs_fit,
            contact_probability=np.nanmedian(np.asarray(cp)[uv_valid], axis=0),
            source_hand_supported=linear_at(hand['t'], hand['valid'][:, side].astype(float), t)>.999,
            playback_time_s=task['playback_time_s'],
            contact_source_hand_index=inference['hand_order'].index(event['acting_hand']),
            contact_source_hand_order=np.asarray(inference['hand_order']), **extra)
        np.savez_compressed(dest/'geometry.npz', **native_geometry(folder, s['collision_geom_prefixes'], s['dexagent_root']))
        rows.append(dict(id=identity, split=video['split'], source_hashes=source_hashes,
                         source_image_sha256=sha256(dest/'source.jpg'), frames=len(t),
                         contact_probability_hand=dict(name=event['acting_hand'],
                             source_index=inference['hand_order'].index(event['acting_hand']),
                             source_order=inference['hand_order'])))
        print('Prepared '+identity, flush=True)
    write_json(output/'evidence.json', dict(episodes=rows, image_evidence='camera-frame network predictions, not measured 2-D ground truth',
        contact_prior='cached video contact probabilities, not DeepContact predictions',
        original_source_preserved=True, contactopt=read_json(s['contactopt_provenance'])))


def optimize(prepared, settings):
    import torch
    import smplx
    from .contact_articulation import mano_world, rotation_matrix
    from .contact_articulation import finger_regions
    from .surface_contact_geometry import TriangleSurface, mesh_sdf, scene_penetration
    from .contactopt_kernel import capsule_contact
    from .surface_contact_playback import collision_samples
    from .joint_contact import anatomical_patches, opposed_anchors, SilhouetteObjective, project,object_image_observations
    torch.set_num_threads(settings['threads'])
    inp = read_npz(prepared/'input.npz'); geometry = read_npz(prepared/'geometry.npz')
    surface = TriangleSurface(geometry['object_triangles']); sdf = surface.grid(settings['sdf_resolution'])
    device = settings.get('device', 'cpu'); tensor = lambda x: torch.as_tensor(np.asarray(x).copy(), dtype=torch.float32, device=device)
    layer = smplx.MANOLayer(str(Path(settings['mano']).parent), is_rhand=True, use_pca=False).to(device).eval()
    t = inp['t']; n = len(t); side = int(inp['side'])
    controls = np.linspace(t[0], t[-1], int(np.ceil((t[-1]-t[0])*settings['control_hz']))+1)
    basis = tensor(CubicSpline(controls, np.eye(len(controls)), axis=0, bc_type='natural')(t))
    grid = tensor(sdf['sdf'])[None,None]; low=tensor(sdf['low']); high=tensor(sdf['high'])
    planes = [tensor(geometry[k]) for k in geometry if k.startswith('scene_planes_')]
    bounds = tensor(geometry['scene_bounds'])
    object_vertices=tensor(np.unique(geometry['object_triangles'].reshape(-1,3),axis=0))
    visual_vertices=tensor(np.unique(geometry['visual_triangles'].reshape(-1,3),axis=0))
    rot0=tensor(inp['rotations']); wrist0=tensor(inp['wrist']); op0=tensor(inp['object_position']); ort=tensor(inp['object_rotation'])
    betas=tensor(np.broadcast_to(inp['betas'], (n,10))); contact=torch.as_tensor(inp['contact'], device=device)
    phase=tensor(inp['weight']); scale=float(inp['scale']); dt=tensor(np.diff(t))
    with torch.no_grad(): j0,v0=mano_world(layer,rot0,betas,wrist0,scale,side)
    anchor=int(np.flatnonzero(inp['contact'])[len(np.flatnonzero(inp['contact']))//2])
    thumb,opposing=finger_regions(v0[anchor].cpu().numpy(),j0[anchor].cpu().numpy())
    cp=np.asarray(inp['contact_probability']); patch=[]
    for region in [thumb,opposing]:
        indices=np.flatnonzero(region)
        patch.append(indices[np.argsort(cp[indices])[-settings['patch_vertices']:]])
    joint_settings=settings.get('joint_fit')
    if joint_settings:
        patch, confidence = anatomical_patches(layer.lbs_weights.cpu().numpy(),
            inp['contact_probability_time'],inp['contact'],settings['patch_vertices'])
        confidence=tensor(confidence)
        anchors=tensor(opposed_anchors(surface,j0.cpu().numpy(),inp['object_rotation'],joint_settings.get('contact_axis_local')))
        object_obs=object_image_observations(inp)
        silhouette=SilhouetteObjective(object_obs['mask'],object_obs['human'],
            object_obs['valid'],object_obs['fit'],joint_settings['silhouette_resolution'],joint_settings['silhouette_softness_px'])
        object_i=np.clip(np.searchsorted(t,object_obs['t']),1,n-1);object_l=object_i-1
        object_a=tensor((np.clip(object_obs['t'],t[0],t[-1])-t[object_l])/(t[object_i]-t[object_l]))[:,None,None]
        object_camera=tensor(object_obs['camera']);object_K=tensor(object_obs['intrinsics'])
    patch_ids=torch.as_tensor(np.concatenate(patch),device=device)
    # Preserve which skin region is expected to touch; optimize distances, not
    # a moving minimum over all fingers that can silently switch the grasp.
    x=torch.nn.Parameter(torch.zeros((len(controls),57 if joint_settings else 54),device=device))
    limits=tensor([settings['max_wrist_shift_m']]*3+[settings['max_root_angle_rad']]*3+
                  [settings['max_finger_angle_rad']]*45+[settings['max_object_shift_m']]*3+
                  ([joint_settings['max_object_angle_rad']]*3 if joint_settings else []))
    def decode():
        delta=(basis@x).clamp(-1.,1.)*limits
        rot=rotation_matrix(delta[:,3:51].reshape(n,16,3))@rot0
        wrist=wrist0+delta[:,:3]
        obj=op0+delta[:,51:54]*phase[:,None]
        object_rotation=rotation_matrix(delta[:,54:57]*phase[:,None])@ort if joint_settings else ort
        joints,vertices=mano_world(layer,rot,betas,wrist,scale,side)
        local=(vertices-obj[:,None])@object_rotation
        return delta,rot,wrist,obj,joints,vertices,local,object_rotation
    opt=torch.optim.Adam([x],lr=settings['learning_rate']); records=[]
    obs_i=np.clip(np.searchsorted(t,inp['obs_t']),1,n-1); obs_l=obs_i-1
    obs_a=tensor((np.clip(inp['obs_t'],t[0],t[-1])-t[obs_l])/(t[obs_i]-t[obs_l]))[:,None,None]
    obs_ok=torch.as_tensor(inp['obs_valid']&inp['obs_fit'],device=device)
    camera=tensor(inp['obs_camera']); K=tensor(inp['obs_intrinsics']); uv=tensor(np.nan_to_num(inp['obs_uv']))
    closest=None; normals=None; started=time.monotonic(); stopped='iteration_budget'
    best_loss=np.inf;best_x=None;best_iteration=None
    for it in range(settings['iterations']):
        opt.zero_grad(); delta,rot,wrist,obj,joints,vertices,local,object_rotation=decode()
        # Constrain the trajectory actually played back and independently
        # reviewed: linear skin/translation and shortest-arc rigid rotation.
        path_vertices,path_obj,path_rotation=collision_samples(vertices,obj,object_rotation)
        path_local=(path_vertices-path_obj[:,None])@path_rotation
        path_distance=mesh_sdf(path_local,surface,grid,low,high)
        distance=path_distance[:n]
        skin=local[contact][:,patch_ids]
        if it % settings['correspondence_refresh']==0:
            a,b=surface.closest(skin.detach().cpu().numpy()); closest=tensor(a); normals=tensor(b)
        score=capsule_contact(skin,closest,normals)
        # Far contact starts with a distance gradient; DiffContact sharpens the
        # near-surface solution instead of supplying an almost-flat far gradient.
        gap=distance[contact][:,patch_ids].reshape(-1,len(patch),settings['patch_vertices'])
        contact_loss=((gap.square()*confidence[contact]).sum(-1)/settings['contact_sigma_m']**2).mean() if joint_settings else (gap.square().mean(-1)/settings['contact_sigma_m']**2).mean()
        capsule_loss=(1-score).mean()
        penetration=(-path_distance-settings['penetration_slack_m']).clamp_min(0)
        penetration_loss=(penetration.topk(24,dim=1).values/settings['penetration_sigma_m']).square().mean()
        scene_loss=(scene_penetration(path_vertices,planes,bounds).topk(12,dim=1).values/settings['penetration_sigma_m']).square().mean()
        object_world=object_vertices[None]@path_rotation.transpose(1,2)+path_obj[:,None]
        scene_loss=scene_loss+(scene_penetration(object_world,planes,bounds)/settings['penetration_sigma_m']).square().mean()
        velocity=torch.diff(vertices,dim=0)/dt[:,None,None]
        acceleration=torch.diff(velocity,dim=0)/((dt[1:]+dt[:-1])/2)[:,None,None]
        smooth=acceleration.square().mean()/settings['acceleration_sigma_m_s2']**2
        object_local=local[:,patch_ids]
        stable=contact[1:]&contact[:-1]
        slip=(torch.diff(object_local,dim=0)[stable]/dt[stable,None,None]).square().mean()/settings['slip_sigma_m_s']**2
        oj=joints[obs_l]*(1-obs_a)+joints[obs_i]*obs_a
        cam=(oj-camera[:,None,:3,3])@camera[:,:3,:3]
        pix=cam@K.transpose(1,2); proj=pix[...,:2]/pix[...,2:].clamp_min(.02)
        image_error=torch.linalg.vector_norm(proj-uv,dim=-1)
        image_loss=torch.nn.functional.huber_loss(image_error[obs_ok]/settings['image_sigma_px'],torch.zeros_like(image_error[obs_ok]),delta=1.)
        prior=(delta[:,3:51]/settings['angle_prior_rad']).square().mean()+.1*(delta[:,:3]/settings['wrist_prior_m']).square().mean()
        obj_prior=(delta[:,51:54]/settings['object_prior_m']).square().mean()
        loss=contact_loss+settings['capsule_weight']*capsule_loss+settings['penetration_weight']*(penetration_loss+scene_loss)+smooth+slip+settings['image_weight']*image_loss+.05*prior+obj_prior
        if joint_settings:
            centers=(local[:,patch]*confidence[...,None]).sum(2)
            attraction=((centers[contact]-anchors[contact])/joint_settings['anchor_sigma_m']).square().mean()
            rays=torch.nn.functional.normalize(centers[contact],dim=-1)
            cosine=(rays[:,:1]*rays[:,1:]).sum(-1)
            opposition=(cosine+joint_settings['opposition_margin']).clamp_min(0).square().mean()
            # Interpolate projected mesh samples at the real mask timestamps.
            visual_world=visual_vertices[None]@object_rotation.transpose(1,2)+obj[:,None]
            ov=visual_world[object_l]*(1-object_a)+visual_world[object_i]*object_a
            object_image=silhouette(project(ov,object_camera,object_K),refresh=it%settings['correspondence_refresh']==0)
            object_prior_angle=(delta[:,54:57]/joint_settings['object_angle_prior_rad']).square().mean()
            loss=loss+joint_settings['anchor_weight']*attraction+joint_settings['opposition_weight']*opposition+joint_settings['silhouette_weight']*object_image+joint_settings['pose_prior_weight']*prior+object_prior_angle
        if not torch.isfinite(loss): raise RuntimeError('Non-finite surface-contact objective')
        # The loss describes x before opt.step(). Never export an unscored last
        # Adam update while presenting the preceding iterate's diagnostics.
        value=float(loss.detach())
        if value<best_loss:best_loss=value;best_x=x.detach().clone();best_iteration=it
        loss.backward();torch.nn.utils.clip_grad_norm_([x],10.);opt.step()
        with torch.no_grad(): x.clamp_(-1.,1.)
        if it%25==0 or it==settings['iterations']-1:
            row=dict(iteration=it,loss=float(loss.detach()),contact_gap_rms_m=float(gap.detach().square().mean().sqrt()),
                penetration_max_m=float(penetration.detach().max()),image_error_median_px=float(image_error[obs_ok].detach().median()))
            if joint_settings:row.update(anchor_rms_m=float((centers[contact]-anchors[contact]).detach().square().mean().sqrt()),object_silhouette_loss=float(object_image.detach()))
            records.append(row); print(json.dumps(row),flush=True)
        if time.monotonic()-started>=settings.get('time_budget_s',180):
            stopped='wall_time_budget';break
    with torch.no_grad():
        x.copy_(best_x)
        delta,rot,wrist,obj,joints,vertices,local,object_rotation=decode()
        final_mesh_distance=surface.distance(local.cpu().numpy())
    out={k:v.detach().cpu().numpy() for k,v in dict(rotations=rot,wrist=wrist,object_position=obj,
          joints=joints,vertices=vertices,delta=delta).items()}
    out.update(t=t,object_rotation=object_rotation.cpu().numpy(),faces=inp['faces'],side=inp['side'],
               contact=inp['contact'],source_hand_supported=inp['source_hand_supported'],
               playback_time_s=inp['playback_time_s'],contact_patch_indices=np.stack(patch),
               original_joints=j0.cpu().numpy(),original_vertices=v0.cpu().numpy(),
               object_original_position=inp['object_position'])
    if joint_settings:out.update(contact_patch_weights=confidence.cpu().numpy(),contact_surface_anchors=anchors.cpu().numpy(),
                                contact_region_names=np.array(['thumb','index','middle']),object_original_rotation=inp['object_rotation'])
    return out,dict(iterations=it+1,stop_reason=stopped,elapsed_s=time.monotonic()-started,convergence_claim=False,records=records,
                    selected_iteration=best_iteration,selected_training_loss=best_loss,
                    selection='lowest evaluated training objective; no held-out metrics used',
                    saved_knot_native_penetration_m=float(max(0.,-final_mesh_distance.min())),
                    collision_sampling='saved knots and linear-skin/SLERP-object playback midpoints, matching independent review; not a continuous proof',
                    contact_backend='adapted ContactOpt DiffContact capsules + exact mesh distance near contact; far-field SDF grid',deepcontact_loaded=False,
                    silhouette_geometry='visual mesh convex hull',
                    regional_contact=bool(joint_settings),joint_object_se3=bool(joint_settings),
                    upstream_cpf_network_loaded=False,upstream_homan_renderer_loaded=False)


def fit_episode(request,prepared,output,identity):
    """Isolated bounded worker; no shared model or mutable scene between clips."""
    cfg=read_json(request);s=cfg['surface_contact']
    if identity not in s['episodes']:raise ValueError('Episode not selected in frozen request')
    dest=output/'scene'/identity/'mjlab';src=Path(cfg['baseline_scene'])/identity/'mjlab'
    result,report=optimize(prepared/identity,s)
    np.savez_compressed(dest/'hand-object-trajectory.npz',**result)
    model=read_json(dest/'scene.json')
    model['surface_contact']={'file':'hand-object-trajectory.npz','scope':'planned_full_hand_surface_reference','accepted':False}
    model['replay']['notice']='完整手表面接触候选；原始观测保留，未验收动力学。'
    write_json(dest/'scene.json',model)
    write_json(dest/'fit-report.json',dict(id=identity,optimizer=report,
        source_episode_sha256=sha256(src/'episode.npz'),output_sha256=sha256(dest/'hand-object-trajectory.npz')))


def fit(request, prepared, output):
    from .scene_visibility_probe import clone_config
    cfg=read_json(request);s=cfg['surface_contact'];base=Path(cfg['baseline_scene'])
    if s.get('review_existing_run'):
        reuse_for_review(cfg,'surface_contact.fit',output);return
    output.mkdir(parents=True,exist_ok=False);scene=output/'scene';scene.mkdir();params=read_json(base/'parameters.json');selected=[]
    for entry in params['episodes']:
        identity=entry['id'];src=base/identity;dest=scene/identity/'mjlab'
        model=clone_config(src/'mjlab',dest,[])
        for p in (src/'mjlab').iterdir():
            generated=identity in s['episodes'] and p.name in ['hand-object-trajectory.npz','fit-report.json']
            if p.is_file() and p.name not in ['scene.json','episode.npz'] and not generated:(dest/p.name).symlink_to(p.resolve())
        if (src/'capture').exists():(dest.parent/'capture').symlink_to((src/'capture').resolve(),target_is_directory=True)
        if identity in s['episodes']:
            selected.append(identity)
        entry['scene']=str((dest/'scene.json').resolve())
    workers=int(s.get('fit_workers',1))
    if not 1<=workers<=4 or (s.get('device','cpu')!='cpu' and workers!=1):
        raise ValueError('Use 1-4 CPU workers or one GPU worker')
    if workers==1:
        for identity in selected:
            print('Optimizing '+identity,flush=True);fit_episode(request,prepared,output,identity)
    else:
        import subprocess
        from concurrent.futures import ThreadPoolExecutor
        def launch(identity):
            with (output/(identity+'.log')).open('w') as log:
                subprocess.run([sys.executable,'-m','ego_sim.surface_contact','fit_episode',str(request),
                    str(prepared),str(output),identity],stdout=log,stderr=subprocess.STDOUT,check=True)
            print('Fitted '+identity,flush=True)
        with ThreadPoolExecutor(max_workers=workers) as executor:list(executor.map(launch,selected))
    rows=[read_json(scene/identity/'mjlab/fit-report.json') for identity in selected]
    write_json(scene/'parameters.json',params)
    shutil.copy2(s['events'],scene/'interaction-events.json')
    write_json(output/'fit.json',dict(scene=str(scene.resolve()),episodes=rows,prepared=str(prepared.resolve()),
        fit_workers=workers,original_observations_preserved=True,robot_model_loaded=False,dynamics_steps=0))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    for action,names in [('prepare',['request','output']),('fit',['request','prepared','output']),
                         ('fit_episode',['request','prepared','output','identity'])]:
        q=sub.add_parser(action)
        for name in names:q.add_argument(name,type=str if name=='identity' else Path)
    a=vars(p.parse_args());action=a.pop('action');globals()[action](**a)
