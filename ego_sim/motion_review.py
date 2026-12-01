"""Native rendering and explicit completeness checks for three-point estimates."""
import argparse
from dataclasses import replace
from html import escape
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .photo_pipeline import write_json
from .scene_diagnostics import read_json, sha256
from .scene_diagnostics import read_npz

COLORS=[(110,235,145),(65,160,255),(255,166,65)]


def review(request, registration, filtered, scene, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import mujoco
    from mjlab.viewer.offscreen_renderer import OffscreenRenderer
    from .simulate import RigidEpisode
    from .scene import pose_vector
    from .motion_reconstruction import padded_transform
    cfg=read_json(request);output.mkdir(parents=True,exist_ok=False);rows=[];tiles=[];sections=[]
    reg=read_json(registration/'registration.json');camera_tiles=[]
    smoothing=read_json(filtered/'smoothing.json')
    for video in cfg['videos']:
        identity=video['id'];d=read_npz(filtered/identity/'three-point.npz')
        raw=read_npz(registration/identity/'registered.npz')
        summary=next(x for x in smoothing['episodes'] if x['id']==identity)
        regrow=next(x for x in reg['episodes'] if x['id']==identity)
        dest=output/identity;dest.mkdir()
        fig,axes=plt.subplots(3,1,figsize=(10,7),sharex=True)
        weak=np.isin(raw['camera_status'],['weak_support_correction','unverified_dead_reckoning','unverified_temporal_candidate'])
        weak_ids=np.flatnonzero(weak);half_step=np.median(np.diff(raw['t']))/2
        for axis,ax in enumerate(axes):
            for point,(name,color) in enumerate(zip(['head camera proxy','left wrist','right wrist'],COLORS)):
                color=np.array(color)/255
                ax.plot(d['t'],d['xyz'][:,point,axis],color=color,label=name)
                ax.scatter(d['source_t'],d['raw_xyz'][:,point,axis],s=4,color=color,alpha=.35)
            for j,i in enumerate(weak_ids):
                ax.axvspan(max(raw['t'][0],raw['t'][i]-half_step),min(raw['t'][-1],raw['t'][i]+half_step),
                           color='gray',alpha=.13,label='weak camera constraint' if j==0 else None)
            ax.set_ylabel('XYZ'[axis]+' (model m)');ax.grid(alpha=.2)
        axes[0].legend(ncol=3,fontsize=8);axes[-1].set_xlabel('original video time (s)')
        fig.suptitle(identity+' | line: interpolated/smoothed; dots: raw | gaps remain missing')
        fig.tight_layout();fig.savefig(dest/'trajectory.png',dpi=110);plt.close(fig)
        # Original RGB with raw wrist dots and smoothed wrist rings.
        picks=np.unique(np.linspace(0,len(raw['t'])-1,6).round().astype(int))
        sheet=Image.new('RGB',(768,240*len(picks)),'#18222b')
        for j,i in enumerate(picks):
            rgb=np.array(Image.open(registration/identity/f'capture/images/{i:06d}.jpg'))
            out=rgb.copy();q=int(np.argmin(abs(d['t']-raw['t'][i])))
            A=padded_transform(rgb.shape[1::-1],raw['image_size']);K=np.linalg.inv(A)@raw['intrinsics'][i]
            for side in range(2):
                for xyz,ring in [(d['raw_xyz'][i,side+1],False),(d['xyz'][q,side+1],True)]:
                    if not np.isfinite(xyz).all():continue
                    C=d['camera'][q] if ring else raw['camera'][i]
                    p=(xyz-C[:3,3])@C[:3,:3]@K.T
                    if p[2]<=0:continue
                    uv=np.rint(p[:2]/p[2]).astype(int)
                    cv2.circle(out,tuple(uv),9 if ring else 3,COLORS[side+1],2 if ring else -1,cv2.LINE_AA)
            sheet.paste(Image.fromarray(rgb).resize((384,216)),(0,j*240))
            sheet.paste(Image.fromarray(out).resize((384,216)),(384,j*240))
            ImageDraw.Draw(sheet).text((5,j*240+219),f'{raw["t"][i]:.3f}s | source / raw dots + smoothed rings',fill='white')
        sheet.save(dest/'overlay.jpg',quality=93)
        camera_check=None
        temporal=cfg.get('motion',{}).get('temporal_camera_refinement')
        if temporal and identity in temporal['episodes']:
            from .camera_consistency import review_episode
            camera_check=review_episode(registration,identity,temporal,cfg)
        demo=RigidEpisode(scene/identity/'mjlab');renderer=None
        has_object=demo.cfg['object']['shape']!='none';object_pixels=0;physics=None
        try:
            chosen=np.flatnonzero(np.isfinite(d['xyz'][:,1:]).all((1,2)))
            index=int(chosen[len(chosen)//2]) if len(chosen) else len(d['t'])//2
            demo.set_tracking(index,reference=True);demo.sim.forward()
            view=replace(demo.env.cfg.viewer,width=768,height=512,geom_group=(1,1,1,0,0,1),site_group=(0,)*6)
            renderer=OffscreenRenderer(demo.sim.mj_model,view,demo.scene);renderer.initialize()
            renderer.update(demo.sim.data)
            scn=renderer._renderer.scene
            for point,color in enumerate(COLORS):
                positions=d['xyz'][:,point];valid=np.flatnonzero(np.isfinite(positions).all(1))
                if len(valid)>90:valid=valid[np.linspace(0,len(valid)-1,90).astype(int)]
                for i in valid:
                    if scn.ngeom>=scn.maxgeom:break
                    mujoco.mjv_initGeom(scn.geoms[scn.ngeom],mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([.008,.008,.008]),positions[i],np.eye(3).ravel(),np.r_[np.array(color)/255,1.])
                    # Custom display markers have no model segmentation ID.
                    # mjv_initGeom does not initialize these fields.
                    scn.geoms[scn.ngeom].segid=-1
                    scn.geoms[scn.ngeom].objid=-1
                    scn.ngeom+=1
            pixels=renderer.render().copy();Image.fromarray(pixels).save(dest/'native-overview.jpg',quality=94)
            if has_object:
                model=demo.sim.mj_model
                object_ids=[i for i in range(model.ngeom) if (model.body(model.geom_bodyid[i]).name or '').startswith('object/')]
                renderer._renderer.enable_segmentation_rendering()
                segmentation=renderer.render().copy()
                renderer._renderer.disable_segmentation_rendering()
                object_pixels=int(((segmentation[...,1]==mujoco.mjtObj.mjOBJ_GEOM)&np.isin(segmentation[...,0],object_ids)).sum())
                # Basic interaction check, separate from video reference playback.
                # Do not force a reference pose while stepping physics.
                pose=pose_vector(demo.episode['object'][0]);pose[2]+=.05
                demo.set_object(pose);demo.sim.forward();before=demo.observation()
                demo.prop.write_root_link_velocity_to_sim(demo.tensor([.2,0,0,0,0,0]))
                for _ in range(15):demo.step()
                demo.sim.forward();after=demo.observation()
                colliders=int(np.count_nonzero(model.geom_contype[object_ids]))
                responded=bool(np.isfinite(after).all() and np.linalg.norm(after[:2]-before[:2])>1e-4 and colliders>0)
                physics=dict(passed=responded,colliders=colliders,before=before.tolist(),after=after.tolist(),
                    horizontal_displacement=float(np.linalg.norm(after[:2]-before[:2])),
                    scope='free rigid-body impulse response; not a grasp test',reference_pose_forcing=False)
            tiles.append((identity,pixels))
            if camera_check is not None:
                from .camera_consistency import render_comparison
                camera_tiles.append(render_comparison(demo,registration,identity,dest/'camera-comparison.jpg'))
        finally:
            if renderer is not None:renderer.close()
            demo.env.close()
        valid=np.isfinite(d['xyz']).all(-1)
        endpoint_ok=bool(d['t'][0]>=d['source_t'][0]-1e-8 and d['t'][-1]<=d['source_t'][-1]+1e-8)
        passed=bool(np.diff(d['t']).min()>0 and valid[:,0].all() and (valid[:,1:].sum(0)>0).all()
                    and endpoint_ok and (not has_object or (object_pixels>0 and physics['passed'])))
        if camera_check is not None:passed=passed and camera_check['automatic_checks_passed']
        held=[x['iou'] for x in regrow.get('static_checks',[]) if x['held_out']]
        rows.append(dict(summary,automatic_checks_passed=passed,endpoint_extrapolation=False,temporal_camera_check=camera_check,
            interactive_object_asset=has_object,object_visible_pixels=object_pixels,
            object_physics_check=physics,
            object_initialization_only=demo.cfg.get('object_motion')=='scene_initialization',
            head_proxy=True,metric_accuracy_verified=False,photo_anchors=regrow['anchors'],
            unverified_camera_samples=regrow['unverified_camera_frames'],
            held_out_support_iou_median=float(np.median(held)) if held else None,
            held_out_support_iou_min=float(np.min(held)) if held else None,
            trajectory_sha256=sha256(filtered/identity/'three-point.npz')))
        sections.append(f'<section><h2>{escape(identity)}</h2><p>有效输出帧（头/左/右）：{valid.sum(0).tolist()}；'
            f'相机约束较弱的源采样：{int(weak.sum())}/{len(weak)}（图中灰色区间）；长遮挡保留缺失。'
            f'交互物体：{"已有场景初始摆放，非本视频轨迹" if has_object else "未导出"}。</p>'
            f'<img src="{identity}/native-overview.jpg"><img src="{identity}/trajectory.png"><details><summary>原图投影对照</summary><img src="{identity}/overlay.jpg"></details></section>')
    canvas=Image.new('RGB',(768*2,540*((len(tiles)+1)//2)),'#18222b')
    for i,(name,pixels) in enumerate(tiles):
        x,y=i%2*768,i//2*540;canvas.paste(Image.fromarray(pixels),(x,y));ImageDraw.Draw(canvas).text((x+5,y+516),name,fill='white')
    if camera_tiles:
        camera_height=sum(round(im.height*canvas.width/im.width) for im in camera_tiles)
        joined=Image.new('RGB',(canvas.width,canvas.height+camera_height),'#18222b');joined.paste(canvas)
        offset=canvas.height
        for im in camera_tiles:
            im=im.resize((canvas.width,round(im.height*canvas.width/im.width)));joined.paste(im,(0,offset));offset+=im.height
        canvas=joined
    canvas.save(output/'comparison.jpg',quality=94)
    report=dict(schema='ego_sim.motion_review.v1',episodes=rows,
        automatic_gates_passed=all(x['automatic_checks_passed'] for x in rows),
        visual_review_required=True,scene=str(scene.resolve()),scope='three-point estimated trajectories and replay integrity; not ground-truth pose or grasp',
        delivery_claims=dict(three_point_trajectories=True,metric_scale=False,dynamic_grasp=False),
        limitations=['Head is the camera optical center proxy.','Long hand occlusions remain NaN.',
                     'Surface registration has ambiguous or weak intervals; per-frame evidence is retained.'])
    write_json(output/'review.json',report)
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>三点轨迹重建</title>'
        '<style>body{font:16px/1.7 system-ui;max-width:1100px;margin:30px auto;background:#f3f6f8;color:#193046;padding:20px}section{background:white;padding:20px;margin:25px 0}img{max-width:100%}</style>'
        '<h1>新增视频 · 三点估计轨迹</h1><p>绿：头部相机代理；蓝：左手腕；橙：右手腕。原始 PTS，短缺口插值后平滑。轨迹光滑不表示几何准确；未见的手和未经约束的相机区间均保留状态。</p>'
        +''.join(sections))
    print({'episodes':len(rows),'automatic_gates_passed':report['automatic_gates_passed']},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['request','registration','filtered','scene','output']:p.add_argument(name,type=Path)
    review(**vars(p.parse_args()))
