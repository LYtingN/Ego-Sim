"""Build shared mesh assets and mjlab episodes from photo and ego evidence.

Run with a JSON recipe. Inputs are immutable stage artifacts; output is a new
versioned package. Camera/hand inference and instance propagation are reusable
upstream CLIs. This stage fits geometry, preserves provenance and exports replay.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation,Slerp
from .interaction_alignment import world_support,align_episode,rectangle_cover,support_at
from .interaction_can import observations,fitted_size,fit_poses,texture_mesh,review,constrain_support
from .photo_pipeline import write_json
from .scene_diagnostics import sha256
from .scene_diagnostics import read_npz
from .shared_world import verify_world, snapshot, identifier


def box_mesh(lower,upper):
    import trimesh
    mesh=trimesh.creation.box(extents=np.asarray(upper)-lower)
    return np.asarray(mesh.vertices)+(np.asarray(upper)+lower)/2,np.asarray(mesh.faces,np.int32)


def scene_assets(support,folder,profile):
    from .video_scene_assets import export_glb
    folder.mkdir(parents=True)
    mesh=read_npz(support['inputs']['surface']);W=support['world']
    mesh['bg_xyz']=mesh['bg_xyz']@W[:3,:3].T+W[:3,3]
    vertices=mesh['bg_xyz'];on_top=(np.abs(vertices[:,2])<profile['plane_tolerance']*2)&support_at(support,vertices[:,:2])
    vertices[on_top,2]=0
    # Store the photographic mesh once; both episodes reference this asset.
    np.savez_compressed(folder/'scene.npz',**{k:mesh[k] for k in ('bg_xyz','bg_tri','bg_uv','bg_rgb')})
    export_glb({'vertices':vertices,'faces':mesh['bg_tri'],'uv':mesh['bg_uv'],'texture':mesh['bg_rgb']},str(folder/'scene.glb'))
    parts=[]
    for x0,y0,x1,y1 in rectangle_cover(support['grid']):
        lo=support['origin']+np.array([x0,y0])*support['step'];hi=support['origin']+np.array([x1,y1])*support['step']
        parts.append(box_mesh(np.r_[lo,-profile['support_thickness']],np.r_[hi,0.]))
    values={}
    for i,(v,f) in enumerate(parts):values.update({f'collision_vertices_{i}':v,f'collision_faces_{i}':f})
    values['vertices']=np.concatenate([v for v,_ in parts]);values['faces']=np.concatenate([f+i*8 for i,(_,f) in enumerate(parts)])
    np.savez_compressed(folder/'support.npz',**values)
    lo,hi=support['floor_bounds'];v,f=box_mesh(np.r_[lo,support['floor']-.03],np.r_[hi,support['floor']])
    np.savez_compressed(folder/'floor.npz',vertices=v,faces=f,collision_vertices_0=v,collision_faces_0=f)
    np.savez_compressed(folder/'support-evidence.npz',world_from_photo=W,occupancy=support['grid'],origin=support['origin'],step=support['step'])
    return {'visual_triangles':int(len(mesh['bg_tri'])),'planarized_visual_vertices':int(on_top.sum()),
            'support_convex_parts':len(parts),'support_plane_inlier_fraction':support['plane_inlier_fraction'],
            'floor_height':support['floor'],'support_thickness_prior':profile['support_thickness'],
            'collision_scope':'observed tabletop footprint and bounded inferred floor; chairs remain visual meshes',
            'hidden_geometry_recovered':False,'representation':'textured triangle meshes, no Gaussian splats'}


def object_track(rows,times,radius,height,max_gap):
    """Interpolate only short accepted gaps. Released tails are explicitly inferred."""
    accepted=[r for r in rows if r['accepted']]
    if len(accepted)<2:raise ValueError('Insufficient accepted object observations')
    key=np.array([r['time'] for r in accepted]);poses=np.array([r['pose'] for r in accepted])
    result=np.full((len(times),4,4),np.nan);state=np.full(len(times),'missing',dtype='<U32')
    interp=Slerp(key,Rotation.from_matrix(poses[:,:3,:3]))
    for i,t in enumerate(times):
        closest=int(np.argmin(abs(key-t)))
        if abs(key[closest]-t)<1e-6:
            result[i]=poses[closest];state[i]='silhouette_fit';continue
        j=np.searchsorted(key,t)
        if 0<j<len(key) and key[j]-key[j-1]<=max_gap:
            alpha=(t-key[j-1])/(key[j]-key[j-1]);result[i]=np.eye(4)
            result[i,:3,3]=(1-alpha)*poses[j-1,:3,3]+alpha*poses[j,:3,3]
            result[i,:3,:3]=interp([t]).as_matrix()[0];state[i]='interpolated'
        elif j>=len(key) and len(accepted)>1 and accepted[-1]['resting'] and accepted[-2]['resting']:
            result[i]=poses[-1];state[i]='inferred_stationary_tail'
        elif 0<j<len(key) and accepted[j-1]['resting'] and accepted[j]['resting'] and np.linalg.norm(poses[j,:3,3]-poses[j-1,:3,3])<radius:
            result[i]=poses[j-1];state[i]='inferred_stationary_gap'
    # Rotation interpolation must not dip below the shared support plane.
    finite=np.isfinite(result).all((1,2));zaxis=result[finite,2,:3]
    clearance=radius*np.linalg.norm(zaxis[:,:2],axis=1)+height/2*np.abs(zaxis[:,2])
    lifts=np.maximum(0.,clearance-result[finite,2,3]);result[finite,2,3]+=lifts
    return result,state,{'source_keyframes':len(key),'state_counts':{str(k):int(v) for k,v in zip(*np.unique(state,return_counts=True))},
                         'maximum_interpolation_gap_s':max_gap,'maximum_nonpenetration_lift':float(lifts.max(initial=0)),
                         'stationary_inference_is_observation':False}


def export_episode(root,config,episode,rows,radius,height,profile):
    dest=root/config['id'];folder=dest/'mjlab';folder.mkdir(parents=True);capture=dest/'capture/images';capture.mkdir(parents=True)
    hand=read_npz(Path(config['hands'])/'hands.npz');camera=episode['camera'];times=episode['t']
    if not np.allclose(hand['t'],times):raise ValueError('Hand and camera sample timestamps disagree')
    def to_world(p):return np.einsum('tij,thkj->thki',camera[:,:3,:3],p*episode['scale'])+camera[:,None,None,:3,3]
    joints,vertices=to_world(hand['hands_camera']),to_world(hand['vertices_camera'])
    objects,states,track_report=object_track(rows,times,radius,height,profile['max_object_interpolation_gap_s'])
    rgb=episode['frames'][0]['rgb'];K=np.array([f['intrinsics'] for f in episode['frames']])
    scene={'object':{'shape':'mesh','asset_npz':'../../assets/can.npz','size_m':[radius*2,radius*2,height],
                     'mass_kg':profile['mass_kg'],'friction':profile['friction'],
                     'physical_parameter_source':'explicit unmeasured defaults'},
           'background_asset_npz':'../../assets/scene.npz','hand_tracking':True,'hand_marker_kind':'decoded MANO wrist',
           'support':{'size_m':[1,1]},'physical_scene':{'static_objects':[
                {'name':'table_support','shape':'mesh','asset_npz':'../../assets/support.npz','collision_only':True,
                 'position':[0,0,0],'quaternion':[1,0,0,0]},
                {'name':'observed_floor','shape':'mesh','asset_npz':'../../assets/floor.npz','collision_only':True,
                 'position':[0,0,0],'quaternion':[1,0,0,0]}]},
           'calibrated_render_camera':True,'render_background_mesh':True,'appearance':'baked_rgb',
           'replay':{'default_background':'纹理网格'},
           'physics':{'max_contacts':256,'max_constraints':768,'timestep_s':.002},
           'viewer':{'distance':2.8,'elevation':-45,'azimuth':30,'lookat':[0,.35,0]},
           'provenance':{'head':'EgoHSI3R camera proxy, photo anchored, tabletop/contact constraints; not anatomical head',
                         'hands':'EgoHSI3R MANO rotations; mirrored right model for left shape',
                         'reference_trajectories_used':False,'metric_scale_measured':False,
                         'geometry':'shared photo textured mesh + fitted closed can mesh',
                         'raw_rgb_source':str(Path(config['video']).resolve())}}
    np.savez_compressed(folder/'episode.npz',t=times,source_frame=episode['source_frame'],camera=camera,head=camera,
                         camera_raw=episode['camera_raw'],hands=joints,hand_vertices=vertices,hand_valid=hand['valid'],hand_faces=hand['faces'],
                         object=objects,object_state=states,intrinsics=K[0],intrinsics_per_frame=K,image_size=rgb.shape[1::-1],
                         top_rgb=np.full((256,256,3),180,np.uint8),static_box_textures=np.full((2,256,256,3),180,np.uint8))
    write_json(folder/'scene.json',scene)
    with (dest/'trajectory.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['time_s','source_frame','head_x','head_y','head_z',
            'head_qw','head_qx','head_qy','head_qz','left_wrist_x','left_wrist_y','left_wrist_z',
            'right_wrist_x','right_wrist_y','right_wrist_z','can_x','can_y','can_z','can_qw','can_qx','can_qy','can_qz','can_state'])
        for i,t in enumerate(times):
            quat=Rotation.from_matrix(camera[i,:3,:3]).as_quat(scalar_first=True)
            oq=Rotation.from_matrix(objects[i,:3,:3]).as_quat(scalar_first=True) if np.isfinite(objects[i]).all() else np.full(4,np.nan)
            writer.writerow([t,episode['source_frame'][i],*camera[i,:3,3],*quat,*joints[i,0,0],*joints[i,1,0],*objects[i,:3,3],*oq,states[i]])
    for i,frame in enumerate(episode['frames']):Image.fromarray(frame['rgb']).save(capture/f'{i:06d}.jpg',quality=95)
    review(rows,radius,height,dest/'can-fit.jpg')
    np.savez_compressed(dest/'object-keyframes.npz',t=[r['time'] for r in rows],object=[r['pose'] for r in rows],
                         object_raw=[r.get('pose_before_contact',r['pose']) for r in rows],accepted=[r['accepted'] for r in rows],
                         silhouette_iou=[r['iou'] for r in rows],resting=[r['resting'] for r in rows])
    inference=json.loads((Path(config['geometry'])/'inference.json').read_text());handreport=json.loads((Path(config['hands'])/'hands.json').read_text())
    report={'id':config['id'],'frames':len(times),'last_time_s':float(times[-1]),'source_video_sha256':sha256(config['video']),
            'camera_estimate_frames':len(times),'hand_valid_frames_left_right':hand['valid'].sum(0).tolist(),
            'object':track_report,'accepted_silhouette_iou_median':float(np.median([r['iou'] for r in rows if r['accepted']])),
            'alignment':episode['alignment'],'support_constraints':episode['support_constraints'],
            'inference':inference,'hand_decoder':{k:v for k,v in handreport.items() if k!='projection_diagnostics'},
            'fullbody_recovered':False,'human_grasp_dynamics_validated':False,
            'fit_rows':[{k:r[k] for k in ('index','time','iou','accepted','resting','fit_error_px')} for r in rows]}
    write_json(dest/'reconstruction.json',report)
    return report


def build(recipe_path,output=None):
    recipe_path=Path(recipe_path).resolve();config=json.loads(recipe_path.read_text())
    if config['schema']!='ego_sim.mesh_interaction.v1':raise ValueError('Unsupported recipe schema')
    project=Path(__file__).resolve().parents[1]
    # Recipe paths are relative to explicit project_root or the repository root.
    base=(recipe_path.parent/config['project_root']).resolve() if 'project_root' in config else project
    for key in ('world','output'):config[key]=str((base/config[key]).resolve())
    for ep in config['episodes']:
        identifier(ep['id'])
        for key in ('video','observations','anchors','geometry','hands','targets'):ep[key]=str((base/ep[key]).resolve())
        infer=json.loads((Path(ep['geometry'])/'inference.json').read_text())
        if infer['status']!='complete' or infer['source_sha256']!=sha256(ep['video']):raise ValueError('Camera evidence is incomplete or stale')
        target=json.loads((Path(ep['targets'])/'tracking.json').read_text());hand=json.loads((Path(ep['hands'])/'hands.json').read_text())
        if target['status']!='complete' or hand['status']!='complete':raise ValueError('Target or hand stage incomplete')
        sampling=json.loads((Path(ep['observations'])/'sampling.json').read_text())
        if sampling['video_sha256']!=infer['source_sha256']:raise ValueError('Observation and joint inference videos disagree')
        if hand['source_sha256']!=sha256(Path(ep['geometry'])/'inference.json'):raise ValueError('Hand decoder used different geometry')
        for name,digest in target['source_sha256'].items():
            if sha256(Path(ep['observations'])/name)!=digest:raise ValueError('Target tracking observations changed')
        if sha256(Path(ep['targets'])/'masks.npz')!=target['masks_sha256']:raise ValueError('Target evidence changed')
        if sha256(Path(ep['hands'])/'hands.npz')!=hand['hands_sha256']:raise ValueError('Hand evidence changed')
    verify_world(Path(config['world']));root=Path(output or config['output']).resolve();root.mkdir(parents=True,exist_ok=False)
    config['output']=str(root)
    write_json(root/'recipe.json',config);code=snapshot(root)
    report={'schema':config['schema'],'status':'building','representation':'mesh','code_sha256':code,'episodes':[],
            'metric_scale_measured':False,'human_grasp_dynamics_validated':False,'training_ready':False}
    write_json(root/'reconstruction.json',report)
    try:
        profile=config['profile']
        if profile['object_prior']!='cylinder':raise ValueError('This backend currently supports the cylinder prior; provide another fitter for other shapes')
        support=world_support(config['world'],profile);report['scene']=scene_assets(support,root/'assets',profile)
        episodes=[];allrows=[]
        for paths in config['episodes']:
            print('Aligning',paths['id'],flush=True);ep=align_episode(paths['geometry'],paths['anchors'],support,profile)
            episodes.append(ep);allrows.append(observations(ep,paths))
        radius,height,size=fitted_size(allrows);print('Shared can',size,flush=True);report['can']=size;fitted=[]
        for ep,rows in zip(episodes,allrows):
            fit=fit_poses(rows,radius,height,support);ep['support_constraints']=constrain_support(ep,fit,support,radius,height)
            fitted.append(fit)
        report['can'].update(texture_mesh(radius,height,fitted,root/'assets/can.npz'))
        for paths,ep,rows in zip(config['episodes'],episodes,fitted):
            result=export_episode(root,paths,ep,rows,radius,height,profile);report['episodes'].append({k:result[k] for k in ('id','frames','last_time_s','hand_valid_frames_left_right','object','accepted_silhouette_iou_median')})
        verify_world(Path(config['world']));report['status']='built_pending_native_validation'
        report['asset_sha256']={p.name:sha256(p) for p in sorted((root/'assets').iterdir()) if p.is_file()}
        write_review(root,report)
    except BaseException as error:report.update(status='failed',error=f'{type(error).__name__}: {error}');raise
    finally:write_json(root/'reconstruction.json',report)
    return root


def write_review(root,report):
    links=''.join(f'<section><h2>{ep["id"]}</h2><video controls width="768" src="{ep["id"]}/mjlab/comparison.mp4"></video><p><a href="{ep["id"]}/mjlab/comparison-frames.jpg">Native mjlab comparison</a> · <a href="{ep["id"]}/reconstruction.json">Evidence and corrections</a></p><img width="100%" src="{ep["id"]}/can-fit.jpg"></section>' for ep in report['episodes'])
    (root/'review.html').write_text('<!doctype html><meta charset="utf-8"><title>Mesh interaction reconstruction</title><style>body{max-width:1100px;margin:32px auto;background:#181a20;color:#eee;font:16px system-ui}a{color:#8bcfff}section{margin:40px 0}</style><h1>Mesh scene, can and ego trajectories</h1><p>Photo triangle mesh; shared fitted cylinder; camera and decoded hands. Green silhouettes pass the fit gate; red are rejected. Metric scale and dynamics parameters are estimated. Reference playback is not a dynamically reproduced human grasp.</p><p><a href="assets/scene.glb">Scene GLB</a> · <a href="assets/can.glb">Can GLB</a> · <a href="reconstruction.json">Build report</a></p>'+links)



def prepare_inputs(recipe_path,python):
    """Run missing model stages; completed immutable caches are checked in build."""
    recipe_path=Path(recipe_path).resolve();cfg=json.loads(recipe_path.read_text())
    base=(recipe_path.parent/cfg['project_root']).resolve() if 'project_root' in cfg else Path(__file__).resolve().parents[1]
    options=cfg.get('inference',{'size':384,'subsample':10,'device':'cpu'})
    env={**os.environ,'HF_HOME':str(base/'models/hf'),'TORCH_HOME':str(base/'models/torch'),
         'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','YOLO_CONFIG_DIR':'/tmp/ego-yolo',
         'OMP_NUM_THREADS':'6','OPENBLAS_NUM_THREADS':'2'}
    for ep in cfg['episodes']:
        paths={k:base/ep[k] for k in ('video','observations','geometry','hands','targets')}
        stages=[('geometry','inference.json',['ego_sim.egohsi3r',str(paths['video']),str(paths['geometry']),
                    '--device',options['device'],'--size',str(options['size']),'--subsample',str(options['subsample']),
                    '--reset-interval','0','--no-ttt3r']),
                ('hands','hands.json',['ego_sim.interaction_hands',str(paths['geometry']),str(paths['hands'])]),
                ('targets','tracking.json',['ego_sim.interaction_targets',str(paths['observations']),str(paths['targets']),
                    '--target-label',cfg['profile']['target_label'],'--device',options['device']])]
        for key,report,command in stages:
            if paths[key].exists():
                manifest=paths[key]/report
                if not manifest.exists() or json.loads(manifest.read_text()).get('status')!='complete':
                    raise ValueError(f'Incomplete stage {paths[key]}; choose a new output path to retry')
                state=json.loads(manifest.read_text())
                if key=='geometry':
                    required={'size':options['size'],'subsample':options['subsample'],'reset_interval':0,'ttt3r':False}
                    if any(state['configuration'].get(k)!=v for k,v in required.items()):
                        raise ValueError('Geometry cache uses different inference settings; choose a new geometry directory')
                if key=='targets' and state['target_label']!=cfg['profile']['target_label']:
                    raise ValueError('Target cache uses a different semantic label')
                continue
            paths[key].parent.mkdir(parents=True,exist_ok=True)
            with paths[key].with_suffix('.log').open('w') as log:
                subprocess.run([str(python),'-m',*command],cwd=base,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)


def native_checks(root,python,render=False):
    config=json.loads((root/'recipe.json').read_text());env={**os.environ,'LIBGL_ALWAYS_SOFTWARE':'1','EGL_PLATFORM':'surfaceless','MUJOCO_GL':'egl',
        'MPLCONFIGDIR':'/tmp/ego-mpl','WARP_CACHE_PATH':'/tmp/ego-warp','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'}
    for ep in config['episodes']:
        folder=root/ep['id']/'mjlab'
        for module in ['ego_sim.rigid_interaction','ego_sim.interaction_validate','ego_sim.interaction_rollout']+(['ego_sim.render_video'] if render else []):
            with (folder/(module.split('.')[-1]+'.log')).open('w') as log:
                subprocess.run([str(python),'-m',module,str(folder)],check=True,env=env,stdout=log,stderr=subprocess.STDOUT)
        result=json.loads((folder/'rigid-interaction.json').read_text())
        if not result['pass']:raise RuntimeError(f'Native rigid interaction failed: {ep["id"]}')
    report=json.loads((root/'reconstruction.json').read_text());report['native_rigid_interaction_pass']=True
    grasp=all(json.loads((root/ep['id']/'mjlab/grasp-rollout.json').read_text())['pass'] for ep in config['episodes'])
    placement=all(json.loads((root/ep['id']/'reconstruction.json').read_text())['support_constraints'].get('placement_validated',False) for ep in config['episodes'])
    report['human_grasp_dynamics_validated']=grasp;report['placement_validated']=placement
    report['status']='interaction_validated' if grasp and placement else 'interaction_validation_failed'
    write_json(root/'reconstruction.json',report)
    if not (grasp and placement):raise RuntimeError('Full interaction acceptance failed: inspect placement and grasp-rollout reports')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('recipe',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--validate',action='store_true');p.add_argument('--render',action='store_true')
    p.add_argument('--prepare',action='store_true');p.add_argument('--inference-python',type=Path,default=Path('.venv-interaction-cpu/bin/python'))
    p.add_argument('--mjlab-python',type=Path,default=Path(sys.executable))
    a=p.parse_args()
    if a.prepare:prepare_inputs(a.recipe,a.inference_python.absolute())
    root=build(a.recipe,a.output)
    if a.validate or a.render:native_checks(root,a.mjlab_python.absolute(),a.render)
    print(root)
