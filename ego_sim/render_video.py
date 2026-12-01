"""Render raw reconstruction comparisons; missing poses remain visibly missing."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path

os.environ.setdefault('MUJOCO_GL','egl')

import imageio_ffmpeg
import numpy as np
from PIL import Image,ImageDraw
from mjlab.viewer.offscreen_renderer import OffscreenRenderer

from .hand_visuals import update_hand_meshes
from .render_camera import update_camera
from .scene import PARK,pose_vector
from .simulate import RigidEpisode


def render(folder,stride=1,episode_factory=RigidEpisode):
    demo=episode_factory(folder);model=demo.sim.mj_model
    for g in range(model.ngeom):
        if (model.body(int(model.geom_bodyid[g])).name or '').startswith(('left_','right_')):model.geom_group[g]=4
    width,height=map(int,demo.episode['image_size']);width=min(width,640)//2*2
    height=round(width*demo.episode['image_size'][1]/demo.episode['image_size'][0]/2)*2
    cfg=replace(demo.env.cfg.viewer,width=width,height=height,
                geom_group=(1,1,int(demo.cfg.get('render_background_mesh',False)),1,0,1),site_group=(0,0,0,0,0,0))
    renderer=OffscreenRenderer(model,cfg,demo.scene);renderer.initialize()
    t=demo.episode['t'];fps=1/float(np.median(np.diff(t)))/stride
    path=folder/'comparison.mp4';writer=imageio_ffmpeg.write_frames(str(path),(width*2,height+32),fps=fps,
        codec='libx264',pix_fmt_in='rgb24',pix_fmt_out='yuv420p',macro_block_size=2,
        output_params=['-crf','20','-movflags','+faststart'])
    writer.send(None);rows=[]
    qpos=[];frames=list(range(0,len(t),stride))
    samples=set(np.linspace(0,len(frames)-1,6).round().astype(int).tolist())
    sheet=Image.new('RGB',(width*2,(height+32)*len(samples)));sample_row=0
    try:
        for n,i in enumerate(frames):
            demo.set_tracking(i,reference=True)
            valid=bool(np.isfinite(demo.episode['object'][i]).all())
            demo.set_object(pose_vector(demo.episode['object'][i]) if valid else [*PARK,1.,0,0,0])
            demo.sim.forward();qpos.append(demo.sim.data.qpos[0].cpu().numpy().copy())
            renderer._opt.geomgroup[1]=valid
            update_hand_meshes(renderer,demo.episode,i)
            update_camera(renderer,demo.episode,i)
            renderer.update(demo.sim.data,camera='head/ego')
            rgb=renderer.render()
            real=Image.open(folder.parent/'capture/images'/f'{i:06d}.jpg').convert('RGB').resize((width,height))
            canvas=Image.new('RGB',(width*2,height+32),'#171717');canvas.paste(real,(0,0));canvas.paste(Image.fromarray(rgb),(width,0))
            status=str(demo.episode['object_state'][i]) if 'object_state' in demo.episode else ('tracked/interpolated' if valid else 'OBJECT POSE MISSING')
            text=f'{t[i]:.2f}s | RGB / mjlab reference | {status}'
            ImageDraw.Draw(canvas).text((8,height+8),text,fill='white');writer.send(np.asarray(canvas))
            if n in samples:
                sheet.paste(canvas,(0,sample_row*(height+32)));sample_row+=1
            error=np.asarray(real,dtype=float)-rgb.astype(float)
            rows.append({'frame':i,'object_state':status,'object_pose_valid':valid,'full_frame_psnr_db':float(10*np.log10(255**2/max(float((error**2).mean()),1e-9)))})
            if n%100==0:print(f'Rendered {n}/{len(frames)}',flush=True)
    finally:
        writer.close();renderer.close();demo.env.close()
    sheet.save(folder/'comparison-frames.jpg')
    np.savez_compressed(folder/'raw-contact-states.npz',qpos=np.asarray(qpos),frame_ids=np.asarray(frames))
    report={'frames':rows,'manual_corrections':False,'native_manipulation_execution':False,
            'render':'actual mjlab scene and camera; input RGB only in left comparison panel',
            'hand_meshes_present':'hand_vertices' in demo.episode,
            'training_ready':False}
    (folder/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(path,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--stride',type=int,default=1)
    a=p.parse_args();render(a.run,a.stride)
