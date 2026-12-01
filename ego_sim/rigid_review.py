"""Native, timestamped inspection of rigid-object motion and preservation."""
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


def unchanged_arrays(before,after,excluding=()):
    result={}
    for key,value in before.items():
        if key in excluding:continue
        result[key]=key in after and np.array_equal(value,after[key],equal_nan=value.dtype.kind in 'fc')
    return result


def review(request,observations,fitted,scene,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import mujoco
    from mjlab.viewer.offscreen_renderer import OffscreenRenderer
    from .simulate import RigidEpisode
    from .scene import pose_vector
    from .render_camera import update_camera
    from .motion_reconstruction import padded_transform
    cfg=read_json(request);settings=cfg['rigid_motion'];base=Path(cfg['baseline_scene'])
    output.mkdir(parents=True,exist_ok=False);summaries=[];tiles=[];sections=[]
    reports=read_json(fitted/'fitting.json')['episodes']
    for video in cfg['videos']:
        identity=video['id'];dest=output/identity;dest.mkdir()
        d=read_npz(scene/identity/'mjlab/episode.npz');before=read_npz(base/identity/'mjlab/episode.npz')
        motion=read_npz(fitted/identity/'object-motion.npz');fits=read_json(fitted/identity/'fits.json')
        masks=read_npz(observations/identity/'masks.npz');summary=next(r for r in reports if r['id']==identity)
        preservation=unchanged_arrays(before,d,['object','object_observed','object_state'])
        oldcfg=read_json(base/identity/'mjlab/scene.json');newcfg=read_json(scene/identity/'mjlab/scene.json')
        assets_preserved=all(oldcfg[k]==newcfg[k] for k in ['object','physical_scene','background_asset_npz'])
        # Hold-out source samples were never fitted by the motion optimizer.
        held=[r for r in fits['rows'] if r['held_out']]
        picks=np.unique(np.linspace(0,len(held)-1,min(8,len(held))).round().astype(int)) if held else []
        checks=[held[i] for i in picks]
        if not checks:raise ValueError('Require independent temporal validation frames')
        demo=RigidEpisode(scene/identity/'mjlab');renderer=None;checks_out=[]
        sheet=Image.new('RGB',(1152,250*len(checks)),'#18222b')
        try:
            model=demo.sim.mj_model
            for g in range(model.ngeom):
                if (model.body(int(model.geom_bodyid[g])).name or '').startswith(('left_','right_')):model.geom_group[g]=4
            w,h=map(int,d['image_size'])
            view=replace(demo.env.cfg.viewer,width=w,height=h,geom_group=(1,1,1,0,0,1),site_group=(0,)*6)
            renderer=OffscreenRenderer(model,view,demo.scene);renderer._model.vis.quality.offsamples=0;renderer.initialize()
            object_ids=[g for g in range(model.ngeom) if (model.body(int(model.geom_bodyid[g])).name or '').startswith('object/')]
            for j,row in enumerate(checks):
                i=row['index'];q=int(np.argmin(abs(d['t']-row['time'])));valid=np.isfinite(d['object'][q]).all()
                demo.set_tracking(q,reference=True)
                if valid:demo.set_object(pose_vector(d['object'][q]))
                else:demo.set_object(np.array([0,0,10,1,0,0,0]))
                demo.sim.forward();update_camera(renderer,d,q);renderer.update(demo.sim.data,camera='head/ego')
                pixels=renderer.render().copy();renderer._renderer.enable_segmentation_rendering()
                labels=renderer.render().copy();renderer._renderer.disable_segmentation_rendering()
                predicted=(labels[...,1]==mujoco.mjtObj.mjOBJ_GEOM)&np.isin(labels[...,0],object_ids)
                source=np.array(Image.open(row['image']));A=padded_transform(source.shape[1::-1],[w,h])
                source=cv2.warpPerspective(source,A,(w,h));target=cv2.warpPerspective(masks['masks'][i].astype('uint8'),A,(w,h),flags=cv2.INTER_NEAREST)>0
                human=cv2.warpPerspective(masks['human'][i].astype('uint8'),A,(w,h),flags=cv2.INTER_NEAREST)>0
                union=((predicted|target)&~human).sum();iou=float(((predicted&target)&~human).sum()/max(union,1))
                overlay=source.copy();overlay[predicted]=(overlay[predicted]*.45+np.array([20,245,90])*.55).astype('uint8')
                for x,rgb in enumerate([source,pixels,overlay]):sheet.paste(Image.fromarray(rgb).resize((384,224)),(x*384,j*250))
                ImageDraw.Draw(sheet).text((5,j*250+226),f'{identity} {row["time"]:.3f}s | source / native / overlay | held-out IoU {iou:.3f} | valid {valid}',fill='white')
                checks_out.append(dict(source_index=i,source_time=row['time'],output_frame=q,output_time=float(d['t'][q]),
                    native_iou=iou,pose_valid=bool(valid),object_pixels=int(predicted.sum()),camera_status=row['camera_status']))
            valid_ids=np.flatnonzero(np.isfinite(d['object']).all((1,2)))
            middle=int(valid_ids[len(valid_ids)//2]);demo.set_tracking(middle,reference=True)
            demo.set_object(pose_vector(d['object'][middle]));demo.sim.forward();renderer.update(demo.sim.data)
            scn=renderer._renderer.scene
            for k in valid_ids[np.linspace(0,len(valid_ids)-1,min(120,len(valid_ids))).round().astype(int)]:
                if scn.ngeom>=scn.maxgeom:break
                mujoco.mjv_initGeom(scn.geoms[scn.ngeom],mujoco.mjtGeom.mjGEOM_SPHERE,
                    np.full(3,.006),d['object'][k,:3,3],np.eye(3).ravel(),np.array([.92,.39,.78,1.]))
                scn.geoms[scn.ngeom].segid=-1;scn.geoms[scn.ngeom].objid=-1;scn.ngeom+=1
            overview=renderer.render().copy();Image.fromarray(overview).save(dest/'native-overview.jpg',quality=94)
            # Separate free-physics smoke check; no reference forcing after kick.
            i=int(np.flatnonzero(np.isfinite(d['object']).all((1,2)))[0]);demo.set_tracking(i,reference=True)
            demo.set_object(pose_vector(d['object'][i]));demo.sim.forward()
            before_physics=demo.observation()
            demo.prop.write_root_link_velocity_to_sim(demo.tensor([.2,0,0,0,0,0]))
            for _ in range(15):demo.step()
            demo.sim.forward();after_physics=demo.observation()
            distance=float(np.linalg.norm(after_physics[:2]-before_physics[:2]))
            colliders=int(np.count_nonzero(model.geom_contype[object_ids]))
            physics=dict(free_motion_response=bool(distance>1e-5 and np.isfinite(after_physics).all() and colliders>0),
                horizontal_displacement=distance,before=before_physics.tolist(),after=after_physics.tolist(),
                colliders=colliders,grasp_verified=False,reference_pose_forcing=False)
        finally:
            if renderer is not None:renderer.close()
            demo.env.close()
        sheet.save(dest/'native-comparison.jpg',quality=94)
        fig,ax=plt.subplots(3,1,figsize=(9,6),sharex=True)
        for k in range(3):
            ax[k].plot(d['t'],d['object'][:,k,3],label='reference interpolation',color='#198d60')
            ax[k].scatter(motion['source_t'],motion['source_pose'][:,k,3],s=7,label='fitted samples',color='#e89032')
            ax[k].set_ylabel('XYZ'[k]+' (model m)');ax[k].grid(alpha=.2)
        ax[0].legend();ax[-1].set_xlabel('source video seconds');fig.suptitle(identity+' | missing intervals remain empty')
        fig.tight_layout();fig.savefig(dest/'trajectory.png',dpi=120);plt.close(fig)
        median=float(np.median([r['native_iou'] for r in checks_out]))
        passed=(all(preservation.values()) and assets_preserved and summary['coverage']>=settings.get('min_coverage',.65)
            and summary['held_out_iou_median']>=settings.get('min_validation_iou',.65)
            and median>=settings.get('min_native_iou',.60) and physics['free_motion_response'])
        row=dict(summary,automatic_checks_passed=bool(passed),preserved_arrays=preservation,assets_preserved=assets_preserved,
            native_checks=checks_out,native_iou_median=median,physics=physics)
        summaries.append(row);tile=sheet.crop((0,0,1152,250))
        tile.paste(Image.fromarray(overview).resize((384,224)),(384,0));tiles.append((identity,tile))
        sections.append(f'<section><h2>{escape(identity)}</h2><p>覆盖 {summary["coverage"]:.1%}；时间留出原生 IoU 中位数 {median:.3f}；'
            f'未测真实尺度，未验证抓握，轴向自转未观测。缺失区间保持空值。</p><img src="{identity}/native-overview.jpg"><img src="{identity}/native-comparison.jpg">'
            f'<img src="{identity}/trajectory.png"></section>')
    new={v['id'] for v in cfg['videos']};retained={}
    for ep in read_json(base/'parameters.json')['episodes']:
        if ep['id'] not in new:
            retained[ep['id']]=sha256(base/ep['id']/'mjlab/episode.npz')==sha256(scene/ep['id']/'mjlab/episode.npz')
    canvas=Image.new('RGB',(1152,250*len(tiles)),'#18222b')
    for j,(_,tile) in enumerate(tiles):canvas.paste(tile,(0,j*250))
    canvas.save(output/'comparison.jpg',quality=94)
    report=dict(schema='ego_sim.rigid_review.v1',episodes=summaries,retained_episodes=retained,
        automatic_gates_passed=all(r['automatic_checks_passed'] for r in summaries) and all(retained.values()),
        scene=str(scene.resolve()),visual_review_required=True,
        scope='video-specific known-cylinder motion estimates, not metric ground truth or dynamic grasp',
        limitations=['Silhouette segmentation is estimated, not human-labelled ground truth.',
            'Temporal holdouts validate interpolation; videos remain independently reconstructed, not blind generalization.',
            'Monocular scale, weak camera intervals and axial spin remain uncertain.'])
    write_json(output/'review.json',report)
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Can motion reconstruction</title>'
        '<style>body{font:16px/1.7 system-ui;max-width:1200px;margin:auto;background:#f3f6f8;padding:24px}section{background:white;padding:20px;margin:24px 0}img{max-width:100%}</style>'
        '<h1>新视频 · can 三维运动重建</h1><p>原图、原生 mjlab、投影覆盖和 XYZ 轨迹。绿色是渲染物体；时间留出帧不参与位姿拟合。头手、背景及交互网格保持原版本。</p>'+''.join(sections))
    print({'automatic_gates_passed':report['automatic_gates_passed'],'episodes':len(summaries)},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['request','observations','fitted','scene','output']:p.add_argument(name,type=Path)
    review(**vars(p.parse_args()))
