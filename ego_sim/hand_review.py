"""Native full-hand export audit; projection agreement is not pose ground truth."""
import argparse
from dataclasses import replace
from html import escape
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .hand_reconstruction import rotation_valid
from .photo_pipeline import write_json
from .rigid_review import unchanged_arrays
from .scene_diagnostics import read_json, sha256
from .scene_diagnostics import read_npz


def project(points, camera, intrinsics):
    p=(points-camera[:3,3]) @ camera[:3,:3] @ intrinsics.T
    return p[:,:2]/np.maximum(p[:,2:],1e-9)


def draw_skeleton(rgb, uv, color):
    if not np.isfinite(uv).all():return
    uv=np.rint(np.clip(uv,-10000,10000)).astype(int)
    for j in range(1,21):
        parent=0 if j%4==1 else j-1
        cv2.line(rgb,tuple(uv[parent]),tuple(uv[j]),color,1,cv2.LINE_AA)
    for xy in uv:cv2.circle(rgb,tuple(xy),2,color,-1,cv2.LINE_AA)


def review(request, reconstructed, scene, output):
    import mujoco
    from mjlab.viewer.offscreen_renderer import OffscreenRenderer
    from .hand_visuals import update_hand_meshes
    from .render_camera import update_camera
    from .scene import pose_vector, PARK
    from .simulate import RigidEpisode
    cfg=read_json(request);base=Path(cfg['baseline_scene']);output.mkdir(parents=True,exist_ok=False)
    summaries=read_json(reconstructed/'reconstruction.json')['episodes'];rows=[];tiles=[];sections=[]
    for video in cfg['videos']:
        identity=video['id'];dest=output/identity;dest.mkdir()
        d=read_npz(scene/identity/'mjlab/episode.npz');old=read_npz(base/identity/'mjlab/episode.npz')
        hand=read_npz(reconstructed/identity/'full-hand.npz')
        summary=next(r for r in summaries if r['id']==identity)
        preserved=unchanged_arrays(old,d,['hands','hand_vertices','hand_faces','hand_valid','hand_status',
            'wrist_quat_wxyz','palm_quat_wxyz','finger_local_quat_wxyz'])
        wrist_preserved=np.array_equal(d['hands'][:,:,0],old['hands'][:,:,0],equal_nan=True)
        before=read_json(base/identity/'mjlab/scene.json');after=read_json(scene/identity/'mjlab/scene.json')
        assets=all(before.get(k)==after.get(k) for k in ['object','physical_scene','background_asset_npz'])
        valid=hand['valid'];rotation_ok=bool(rotation_valid(hand['wrist_rotmat'][valid]).all() and
            rotation_valid(hand['finger_local_rotmat'][valid]).all())
        quaternion_ok=all(np.allclose(np.linalg.norm(hand[k][valid],axis=-1),1,atol=1e-6)
            for k in ['wrist_quat_wxyz','palm_quat_wxyz','finger_local_quat_wxyz'])
        picks=np.unique(np.linspace(0,len(hand['source_t'])-1,6).round().astype(int))
        sheet=Image.new('RGB',(1152,250*len(picks)),'#18222b');checks=[];pixels_per_hand=np.zeros(2,int)
        demo=RigidEpisode(scene/identity/'mjlab');renderer=None
        try:
            model=demo.sim.mj_model
            # Native visual MANO mesh, with fingertip collision markers hidden.
            for g in range(model.ngeom):
                if (model.body(int(model.geom_bodyid[g])).name or '').startswith(('left_','right_')):model.geom_group[g]=4
            view=replace(demo.env.cfg.viewer,width=384,height=224,geom_group=(1,1,1,1,0,1),site_group=(0,)*6)
            renderer=OffscreenRenderer(model,view,demo.scene);renderer._model.vis.quality.offsamples=0;renderer.initialize()
            hand_ids=[mujoco.mj_name2id(renderer._model,mujoco.mjtObj.mjOBJ_GEOM,'mano_'+s) for s in ['left','right']]
            for j,i in enumerate(picks):
                source=read_npz(Path(video['hand_geometry'])/f'frames/{i:06d}.npz')
                from .camera_intrinsics_refinement import projection_intrinsics_at
                projection_K=projection_intrinsics_at(d,source['intrinsics'][None],[hand['source_t'][i]])[0]
                q=int(np.argmin(abs(d['t']-hand['source_t'][i])));demo.set_tracking(q,reference=True)
                obj=d['object'][q];demo.set_object(pose_vector(obj) if np.isfinite(obj).all() else np.r_[PARK,1,0,0,0])
                demo.sim.forward();update_hand_meshes(renderer,d,q)
                update_camera(renderer,dict(intrinsics_per_frame=[projection_K],image_size=source['rgb'].shape[1::-1]),0)
                renderer.update(demo.sim.data,camera='head/ego');native=renderer.render().copy()
                renderer._renderer.enable_segmentation_rendering();labels=renderer.render().copy();renderer._renderer.disable_segmentation_rendering()
                counts=[int(((labels[...,0]==g)&(labels[...,1]==mujoco.mjtObj.mjOBJ_GEOM)).sum()) if g>=0 else 0 for g in hand_ids]
                pixels_per_hand+=counts
                rgb=source['rgb'].copy();overlay=rgb.copy();errors=[]
                for side,color in enumerate([(30,155,255),(255,155,30)]):
                    raw=hand['source_joints_camera'][i,side]
                    if np.isfinite(raw).all():
                        p=raw@source['intrinsics'].T;raw_uv=p[:,:2]/p[:,2:]
                        draw_skeleton(overlay,raw_uv,(180,180,180))
                    else:raw_uv=None
                    if valid[q,side]:
                        uv=project(d['hands'][q,side],d['camera'][q],projection_K)
                        draw_skeleton(overlay,uv,color)
                        if raw_uv is not None:errors.extend(np.linalg.norm(uv-raw_uv,axis=1).tolist())
                        # Palm axes demonstrate orientation, not wrist motion direction.
                        from scipy.spatial.transform import Rotation
                        r=Rotation.from_quat(hand['palm_quat_wxyz'][q,side],scalar_first=True).as_matrix()
                        origin=d['hands'][q,side,0];points=np.r_[origin[None],origin[None]+r.T*.045]
                        axes=project(points,d['camera'][q],projection_K).round().astype(int)
                        for endpoint,c in zip(axes[1:],[(255,50,50),(50,230,70),(70,100,255)]):
                            cv2.line(overlay,tuple(axes[0]),tuple(endpoint),c,2,cv2.LINE_AA)
                for col,img in enumerate([rgb,native,overlay]):sheet.paste(Image.fromarray(img).resize((384,224)),(col*384,j*250))
                ImageDraw.Draw(sheet).text((5,j*250+226),f'{identity} {hand["source_t"][i]:.3f}s | source / native MANO / raw gray + exported joints & palm axes',fill='white')
                checks.append(dict(source_index=int(i),source_time=float(hand['source_t'][i]),output_frame=q,
                    output_time=float(d['t'][q]),full_hand_valid=valid[q].tolist(),native_hand_pixels=counts,
                    median_export_vs_raw_projection_px=float(np.median(errors)) if errors else None))
            chosen=np.flatnonzero(valid.all(1));q=int(chosen[len(chosen)//2]) if len(chosen) else int(np.flatnonzero(valid.any(1))[0])
            demo.set_tracking(q,reference=True);demo.sim.forward();update_hand_meshes(renderer,d,q)
            renderer.update(demo.sim.data);Image.fromarray(renderer.render().copy()).save(dest/'native-overview.jpg',quality=94)
        finally:
            if renderer is not None:renderer.close()
            demo.env.close()
        sheet.save(dest/'native-comparison.jpg',quality=94)
        passed=bool(all(preserved.values()) and wrist_preserved and assets and rotation_ok and quaternion_ok and
            (valid.sum(0)>0).all() and (pixels_per_hand>0).all() and summary['source_fk_max_error']<1e-5)
        row=dict(summary,automatic_checks_passed=passed,preserved_arrays=preserved,wrist_positions_preserved=bool(wrist_preserved),
            assets_preserved=assets,rotations_valid=rotation_ok,quaternions_valid=quaternion_ok,
            native_hand_pixels=pixels_per_hand.tolist(),checks=checks,metric_accuracy_verified=False,
            geometric_error_reduction_measured=False,dynamic_grasp_verified=False)
        rows.append(row);tiles.append(sheet.crop((0,250,1152,500)))
        sections.append(f'<section><h2>{escape(identity)}</h2><p>有效整手帧（左/右）{valid.sum(0).tolist()} / {len(valid)}；'
            f'手腕与其他轨迹保留：{bool(wrist_preserved and all(preserved.values()))}。灰色：原始预测；蓝/橙：导出关节；红绿蓝短轴：掌心朝向。</p>'
            f'<img src="{identity}/native-comparison.jpg"><img src="{identity}/native-overview.jpg"></section>')
        print({'id':identity,'passed':passed,'valid':valid.sum(0).tolist()},flush=True)
    combined=Image.new('RGB',(1152,len(tiles)*250),'#18222b')
    for i,tile in enumerate(tiles):combined.paste(tile,(0,i*250))
    combined.save(output/'comparison.jpg',quality=94)
    write_json(output/'review.json',dict(schema='ego_sim.full_hand_review.v1',episodes=rows,
        automatic_gates_passed=all(r['automatic_checks_passed'] for r in rows),visual_review_required=True,scene=str(scene.resolve()),
        scope='full-hand estimated trajectories and export integrity; not pose accuracy or robot grasp',
        inherited_component_status=cfg.get('inherited_component_status',{}),
        limitations=['Source predictions and projections are not independent ground truth.',
            'Root orientation uses video MANO plus estimated world camera; mirrored right MANO supplies the left model.',
            'No measured error reduction, robot retargeting, axial object spin or dynamic grasp claim.']))
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Video full-hand export</title>'
        '<style>body{font:16px/1.7 system-ui;max-width:1200px;margin:auto;background:#f3f6f8;padding:24px}section{background:white;padding:20px;margin:24px 0}img{max-width:100%}</style>'
        '<h1>视频手指关节与手部朝向</h1><p>真实 mjlab 渲染及源预测投影。此检查验证导出与保留；没有人工姿态真值，不能宣称误差降低了多少。'
        '头／手腕／物体与场景沿用原版本，继承的组件验收状态保持不变；未验收抓握。</p>'+''.join(sections))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['request','reconstructed','scene','output']:p.add_argument(name,type=Path)
    review(**vars(p.parse_args()))
