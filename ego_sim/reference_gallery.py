"""Read-only reference collection: native mjlab movies and a sequential viewer.

Mutable viewer files live in isolated preview folders, never in frozen runs.
This renderer performs forward kinematics only and never accepts a candidate.
"""
import argparse
from dataclasses import replace
import json
import os
import shlex
import signal
from pathlib import Path

import numpy as np

from .scene_diagnostics import read_json, write_json, sha256


def prepare(request, output):
    from .scene_visibility_probe import clone_config
    cfg=read_json(request)
    if cfg['schema']!='ego_sim.reference_gallery.v1':raise ValueError('Invalid reference gallery request')
    if cfg.get('bundle'):
        from .demo_bundle import export
        return export(request.resolve().parent/cfg['bundle'], output)
    if cfg.get('workflow_run'):
        from .scene_workflow import inspect,current_step
        run=(request.resolve().parent/cfg['workflow_run']).resolve()
        report=inspect(run);state=read_json(run/'workflow.json')
        required=['surface_contact.prepare','surface_contact.fit','surface_contact.review']
        states={row['operation']:row['status'] for row in report['steps']}
        if any(states.get(name)!='complete' for name in required):
            raise ValueError('Demo requires a complete, hash-verified surface-contact run')
        fitted=run/current_step(state,'surface_contact.fit')['output']
        source=Path(read_json(fitted/'fit.json')['scene'])
        review_path=run/current_step(state,'surface_contact.review')['output']/'review.json'
    else:
        source=(request.resolve().parent/cfg['scene']).resolve()
        review_path=(request.resolve().parent/cfg['review']).resolve() if cfg.get('review') else None
    reviews={r['id']:r for r in read_json(review_path)['episodes']} if review_path else {}
    inventory=read_json(source/'parameters.json')['episodes'];known={e['id'] for e in inventory}
    selected=cfg.get('episodes',[e['id'] for e in inventory])
    if len(set(selected))!=len(selected) or not set(selected)<=known:raise ValueError('Unknown or duplicate episode')
    output.mkdir(parents=True,exist_ok=False);rows=[]
    for identity in selected:
        src=source/identity/'mjlab';dst=output/'episodes'/identity/'mjlab'
        model=clone_config(src,dst,[])
        # Do not link writable replay caches/reports into an immutable baseline.
        for name in ['task-trajectory.npz','hand-object-trajectory.npz','source-reference.npz','full-hand.npz']:
            if (src/name).exists():(dst/name).symlink_to((src/name).resolve())
        capture=src.parent/'capture'
        if capture.exists():(dst.parent/'capture').symlink_to(capture.resolve(),target_is_directory=True)
        model.setdefault('replay',{}).update(trajectory_only=True,comparison_panels=False)
        corrected=bool(model.get('surface_contact'))
        label='完整手接触候选 · 未验收' if corrected else '原有任务轨迹 + 原始手部'
        model['replay']['notice']=label+'；reference 回放，不执行动力学。'
        write_json(dst/'scene.json',model)
        tracked=[src/'scene.json',src/'episode.npz']+[src/n for n in ['task-trajectory.npz','hand-object-trajectory.npz'] if (src/n).exists()]
        evidence={}
        if review_path:
            import shutil
            row=reviews[identity]
            if row['trajectory_sha256']!=sha256(src/'hand-object-trajectory.npz'):
                raise ValueError('Review belongs to a different trajectory: '+identity)
            comparison=review_path.parent/identity/'comparison.jpg'
            if row['comparison_sha256']!=sha256(comparison):raise ValueError('Native comparison changed: '+identity)
            (output/'comparisons').mkdir(exist_ok=True)
            shutil.copy2(comparison,output/'comparisons'/f'{identity}.jpg')
            tracked.extend([review_path,comparison])
            evidence=dict(review=row,comparison=f'comparisons/{identity}.jpg')
        rows.append(dict(id=identity,label=label,full_hand_corrected=corrected,scene=str(dst.resolve()),
            sources_sha256={str(p.resolve()):sha256(p) for p in tracked},**evidence))
    write_json(output/'gallery.json',dict(schema=cfg['schema'],episodes=rows,
        render=cfg.get('render',{}),default_episode=cfg.get('default_episode',selected[0]),
        interpretation='Reference playback only; full hand refinement exists only where explicitly labelled.'))
    write_page(output)
    launcher=Path(__file__).resolve().parents[1]/'scripts/view_mesh_scene.sh'
    (output/'launch.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\nexec bash '+shlex.quote(str(launcher))+' '+shlex.quote(str(output.resolve()))+' "${2:-8788}" "${1:-}"\n')


def verify(row, base=None):
    for name,digest in row['sources_sha256'].items():
        if sha256((base or Path.cwd())/name)!=digest:raise ValueError('Reference source changed: '+name)


class ReferenceState:
    def __init__(self,folder,episode):
        self.episode=episode;self.task=None;self.surface=None
        from .task_playback import TaskPlayback
        from .surface_contact_playback import SurfaceContactPlayback
        if (folder/'task-trajectory.npz').exists():
            with np.load(folder/'task-trajectory.npz') as z:self.task=TaskPlayback(dict(z))
        if (folder/'hand-object-trajectory.npz').exists():
            with np.load(folder/'hand-object-trajectory.npz') as z:self.surface=SurfaceContactPlayback(dict(z));self.side=int(z['side'])

    def sample(self,stamp):
        from scipy.spatial.transform import Rotation
        d=self.episode;i=int(np.argmin(abs(d['t']-stamp)))
        visual=dict(d)
        visual['hands']=d['hands'][i:i+1].copy()
        if 'hand_vertices' in d:visual['hand_vertices']=d['hand_vertices'][i:i+1].copy()
        pose=d['object'][i].copy()
        if self.task:
            p=self.task.sample([stamp]);pose=np.eye(4)
            if p['object_valid'][0]:
                pose[:3,3]=p['object_position'][0];pose[:3,:3]=Rotation.from_quat(p['object_quat_wxyz'][0],scalar_first=True).as_matrix()
            else:pose[:]=np.nan
        if self.surface:
            p=self.surface.sample([stamp]);pose=np.eye(4)
            pose[:3,3]=p['object_position'][0];pose[:3,:3]=p['object_rotation'][0]
            visual['hands'][0,self.side]=p['joints'][0];visual['hand_vertices'][0,self.side]=p['vertices'][0]
        return i,pose,visual


def render_episode(row,settings,output):
    import imageio_ffmpeg
    from PIL import Image,ImageDraw
    from mjlab.viewer.offscreen_renderer import OffscreenRenderer
    from .simulate import RigidEpisode
    from .scene import PARK,pose_vector
    from .hand_visuals import update_hand_meshes
    from .render_camera import update_camera
    verify(row,output);folder=output/row['scene'];dest=output/'movies';dest.mkdir(exist_ok=True)
    movie=dest/(row['id']+'.mp4');meta=movie.with_suffix('.json')
    if meta.exists():
        old=read_json(meta)
        if old['sources_sha256']==row['sources_sha256'] and old['settings']==settings and sha256(movie)==old['movie_sha256']:
            print('Cached '+row['id'],flush=True);return
        raise ValueError('Preview differs; use a fresh output directory')
    demo=RigidEpisode(folder);renderer=None;writer=None
    try:
        d=demo.episode;sampler=ReferenceState(folder,d);width=int(settings.get('width',384))//2*2
        height=round(width*d['image_size'][1]/d['image_size'][0]/2)*2;fps=float(settings.get('fps',6))
        if width<64 or fps<=0:raise ValueError('Positive render dimensions and fps required')
        for g in range(demo.sim.mj_model.ngeom):
            if (demo.sim.mj_model.body(int(demo.sim.mj_model.geom_bodyid[g])).name or '').startswith(('left_','right_')):demo.sim.mj_model.geom_group[g]=4
        cfg=replace(demo.env.cfg.viewer,width=width,height=height,geom_group=(1,1,1,1,0,1),site_group=(0,)*6,enable_shadows=False)
        renderer=OffscreenRenderer(demo.sim.mj_model,cfg,demo.scene);renderer._model.vis.quality.offsamples=0;renderer.initialize()
        writer=imageio_ffmpeg.write_frames(str(movie),(width*3,height+44),fps=fps,codec='libx264',pix_fmt_in='rgb24',pix_fmt_out='yuv420p',macro_block_size=2,output_params=['-crf','23','-movflags','+faststart'])
        writer.send(None);times=np.linspace(d['t'][0],d['t'][-1],int(np.ceil((d['t'][-1]-d['t'][0])*fps))+1)
        rows=[];poster_index=len(times)//2
        for n,stamp in enumerate(times):
            i,pose,visual=sampler.sample(stamp);demo.set_tracking(i,reference=True)
            valid=np.isfinite(pose).all();demo.set_object(pose_vector(pose) if valid else [*PARK,1,0,0,0]);demo.sim.forward()
            renderer._opt.geomgroup[1]=valid
            if 'hand_vertices' in visual:update_hand_meshes(renderer,visual,0)
            update_camera(renderer,d,i);renderer.update(demo.sim.data,camera='head/ego');ego=renderer.render().copy()
            renderer.update(demo.sim.data);orbit=renderer.render().copy()
            index=int(d.get('source_capture_index',np.arange(len(d['t'])))[i]);source_time=float(d.get('source_capture_t',d['t'])[i])
            rgb_path=folder.parent/'capture/images'/f'{index:06d}.jpg'
            canvas=Image.new('RGB',(width*3,height+44),'#17212c')
            if rgb_path.exists():
                with Image.open(rgb_path) as rgb:canvas.paste(rgb.convert('RGB').resize((width,height)),(0,0))
            else:ImageDraw.Draw(canvas).text((8,20),'RGB observation missing',fill='white')
            canvas.paste(Image.fromarray(ego),(width,0));canvas.paste(Image.fromarray(orbit),(width*2,0))
            kind='FULL HAND CANDIDATE (UNACCEPTED)' if row['full_hand_corrected'] else 'TASK PATH + RAW HAND'
            draw=ImageDraw.Draw(canvas);draw.text((6,height+4),f'{row["id"]} | {kind} | source t={stamp:.2f}s | RGB sample={source_time:.2f}s',fill='white')
            draw.text((6,height+23),'RGB (nearest observation)                  mjlab reference / ego                         mjlab reference / orbit',fill='white')
            writer.send(np.asarray(canvas))
            if n==poster_index:canvas.save(movie.with_suffix('.jpg'),quality=91)
            rows.append(dict(source_time_s=float(stamp),source_frame=i,rgb_index=index,rgb_time_s=source_time,object_visible=bool(valid)))
            if n%60==0:print(f'{row["id"]}: {n}/{len(times)}',flush=True)
    finally:
        if writer is not None:writer.close()
        if renderer is not None:renderer.close()
        demo.env.close()
    verify(row,output)
    write_json(meta,dict(id=row['id'],settings=settings,sources_sha256=row['sources_sha256'],movie_sha256=sha256(movie),
        frames=rows,full_clip=True,source_time_playback=True,dynamics_steps=0,reference_only=True))
    print('Rendered '+str(movie),flush=True)


def write_page(output):
    cfg=read_json(output/'gallery.json');rows=[]
    for row in cfg['episodes']:
        if (output/'movies'/f'{row["id"]}.json').exists():
            review=row.get('review',{});m=review.get('metrics',{})
            details=''
            if review:
                iou=m.get('heldout_object_iou_median')
                details=f'接触间隙 P90 {m["contact_gap_p90_m"]*1000:.2f} mm · 最大穿透 {m["max_skin_penetration_m"]*1000:.2f} mm · 罐子图像 IoU '+(f'{iou:.3f}' if iou is not None else '无留出证据')
                details+=' · '+('自动检查通过，仍须视觉验收' if review['automatic_checks_passed'] else '仍有验收项未通过')
            rows.append(dict(id=row['id'],label=row['label'],details=details,comparison=row.get('comparison')))
    payload=json.dumps(rows,ensure_ascii=False).replace('<','\\u003c')
    page='''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>mjlab · 逐段 Reference</title><style>body{background:#111a24;color:#e7edf3;font:16px system-ui;margin:24px auto;max-width:1200px;padding:0 16px}video{width:100%;background:#000}button,select{font:inherit;padding:8px;margin:5px;background:#26394c;color:white;border:1px solid #567}p{color:#b4c4d3}.links a{color:#8fc8ff;margin:10px;display:inline-block}</style>
<h2>mjlab · 逐段 Reference</h2><p>左：原视频最近观测帧　中：mjlab 第一视角　右：mjlab 场景视角。均为参考回放，不是动力学执行。</p>
<button id="prev">上一段</button><select id="episode"></select><button id="next">下一段</button>
<select id="speed"><option value="0.25">0.25 倍</option><option value="0.5">0.5 倍</option><option value="1" selected>1 倍</option></select>
<p id="label"></p><p id="metrics"></p><a id="comparison" style="color:#8fc8ff" target="_blank">查看原生验收对照</a><video id="movie" controls preload="metadata"></video><div class="links" id="links"></div>
<p>标为完整手接触候选的片段尚未通过视觉验收；其他片段保留原有任务轨迹和原始手部。视频按源时间播放；缺失观测保留。交互 3D 回放使用本目录 launch.sh。</p>
<script>const rows=PAYLOAD;const select=document.getElementById('episode'),movie=document.getElementById('movie');
rows.forEach((r,i)=>{const o=document.createElement('option');o.value=i;o.textContent=r.id+' · '+r.label;select.append(o);const a=document.createElement('a');a.href='movies/'+r.id+'.mp4';a.textContent=r.id;document.getElementById('links').append(a)});
function show(i){if(!rows.length)return;i=Math.max(0,Math.min(rows.length-1,i));select.value=i;let r=rows[i];movie.src='movies/'+r.id+'.mp4';movie.poster='movies/'+r.id+'.jpg';document.getElementById('label').textContent=r.label;document.getElementById('metrics').textContent=r.details;let c=document.getElementById('comparison');c.hidden=!r.comparison;c.href=r.comparison||'#';movie.load()}
select.onchange=()=>show(+select.value);document.getElementById('prev').onclick=()=>show(+select.value-1);document.getElementById('next').onclick=()=>show(+select.value+1);
document.getElementById('speed').onchange=e=>movie.playbackRate=+e.target.value;movie.onloadedmetadata=()=>movie.playbackRate=+document.getElementById('speed').value;
show(Math.max(0,rows.findIndex(r=>r.id===DEFAULT)));</script></html>'''
    page=page.replace('PAYLOAD',payload).replace('DEFAULT',json.dumps(cfg['default_episode']))
    temporary=output/f'.index-{os.getpid()}.tmp'
    temporary.write_text(page);temporary.replace(output/'index.html')


def status(output):
    """Verify the deliverable separately from scene reconstruction acceptance."""
    cfg=read_json(output/'gallery.json');rows=[]
    for row in cfg['episodes']:
        verify(row,output)
        movie=output/'movies'/f'{row["id"]}.mp4';meta=movie.with_suffix('.json')
        ready=False
        if movie.exists() and meta.exists():
            report=read_json(meta)
            ready=(report['movie_sha256']==sha256(movie) and report['sources_sha256']==row['sources_sha256']
                   and report['settings']==cfg['render'] and report.get('full_clip',False))
        if row.get('comparison') and sha256(output/row['comparison'])!=row['review']['comparison_sha256']:
            raise ValueError('Copied native comparison changed: '+row['id'])
        rows.append(dict(id=row['id'],movie_verified=ready,full_hand_corrected=row['full_hand_corrected'],
                         automatic_checks_passed=row.get('review',{}).get('automatic_checks_passed')))
    return dict(episodes=rows,complete=bool(rows) and all(r['movie_verified'] for r in rows),
                reference_only=True,reconstruction_accepted=False)


def add_navigation(viewer,rows,index):
    options=tuple(r['id']+' · '+r['label'] for r in rows)
    selected=viewer.server.gui.add_dropdown('视频片段',options=options,initial_value=options[index])
    buttons=viewer.server.gui.add_button_group('逐段查看',options=('上一段','下一段'))
    viewer.next_episode=None
    def choose(target):
        target=max(0,min(len(rows)-1,target))
        if target!=index:
            with viewer.lock:viewer.next_episode=target;viewer.stopped=True
    @selected.on_update
    def changed(event):
        if event.client is not None:choose(options.index(selected.value))
    @buttons.on_click
    def step(event):choose(index+(-1 if event.target.value=='上一段' else 1))


def serve(output,episode=None,port=8788):
    from .replay import ReplayViewer
    cfg=read_json(output/'gallery.json');rows=cfg['episodes'];ids=[r['id'] for r in rows]
    target=episode or cfg['default_episode']
    if target not in ids:
        matches=[i for i in ids if i.rsplit('-',1)[-1]==target.zfill(2)]
        if len(matches)!=1:raise ValueError('Unknown episode: '+target)
        target=matches[0]
    index=ids.index(target);first=True
    while True:
        verify(rows[index],output);viewer=ReplayViewer(output/rows[index]['scene'],port)
        port=viewer.server.get_port()
        viewer.play.value=False;add_navigation(viewer,rows,index)
        for signum in (signal.SIGINT,signal.SIGTERM):
            signal.signal(signum,lambda *_:setattr(viewer,'stopped',True))
        viewer.serve(open_browser=first);first=False
        if viewer.next_episode is None:break
        index=viewer.next_episode


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    q=sub.add_parser('prepare');q.add_argument('request',type=Path);q.add_argument('output',type=Path)
    q=sub.add_parser('render');q.add_argument('output',type=Path);q.add_argument('--episodes',nargs='+')
    q.add_argument('--workers',type=int,choices=range(1,5),default=1)
    q=sub.add_parser('status');q.add_argument('output',type=Path)
    q=sub.add_parser('serve');q.add_argument('output',type=Path);q.add_argument('--episode');q.add_argument('--port',type=int,default=8788)
    a=p.parse_args()
    if a.action=='prepare':prepare(a.request,a.output)
    elif a.action=='status':print(json.dumps(status(a.output),ensure_ascii=False,indent=2))
    elif a.action=='serve':serve(a.output,a.episode,a.port)
    else:
        cfg=read_json(a.output/'gallery.json')
        rows=[row for row in cfg['episodes'] if not a.episodes or row['id'] in a.episodes]
        if a.workers==1:
            for row in rows:render_episode(row,cfg['render'],a.output);write_page(a.output)
        else:
            import subprocess,sys
            from concurrent.futures import ThreadPoolExecutor
            (a.output/'logs').mkdir(exist_ok=True)
            def launch(row):
                with (a.output/'logs'/f'{row["id"]}.log').open('w') as log:
                    subprocess.run([sys.executable,'-m','ego_sim.reference_gallery','render',str(a.output),
                        '--episodes',row['id']],stdout=log,stderr=subprocess.STDOUT,check=True)
                print('Rendered '+row['id'],flush=True)
            with ThreadPoolExecutor(max_workers=a.workers) as executor:list(executor.map(launch,rows))
            write_page(a.output)


if __name__=='__main__':main()
