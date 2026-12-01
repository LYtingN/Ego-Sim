"""Render a static mjlab mesh scene and an orbit without opening network sockets."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import imageio_ffmpeg
import numpy as np
from PIL import Image
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
from .simulate import RigidEpisode
from .scene import pose_vector


def render(folder,frames=60):
    demo=RigidEpisode(folder);renderer=None;writer=None
    try:
        i=demo.first;demo.set_tracking(i,reference=True);demo.set_object(pose_vector(demo.episode['object'][i]));demo.sim.forward()
        center=np.asarray(demo.cfg.get('viewer',{}).get('lookat',[0,0,0]),float)
        offset=demo.episode['camera'][i,:3,3]-center
        angle=float(np.degrees(np.arctan2(offset[1],offset[0])))+180.  # MuJoCo stores the viewing direction.
        cfg=replace(demo.env.cfg.viewer,width=960,height=640,distance=3.4,lookat=tuple(center),elevation=-35,
                    azimuth=angle,geom_group=(1,1,1,0,0,1),site_group=(0,0,0,0,0,0))
        renderer=OffscreenRenderer(demo.sim.mj_model,cfg,demo.scene);renderer.initialize()
        writer=imageio_ffmpeg.write_frames(str(folder/'scene-orbit.mp4'),(960,640),fps=15,codec='libx264',
                 pix_fmt_out='yuv420p',macro_block_size=2,output_params=['-crf','20','-movflags','+faststart'])
        writer.send(None)
        for j,a in enumerate(np.linspace(angle,angle+360,frames,endpoint=False)):
            renderer._cam.azimuth=float(a);renderer.update(demo.sim.data);rgb=renderer.render().copy();writer.send(rgb)
            if j==0:Image.fromarray(rgb).save(folder/'scene-overview.jpg',quality=95)
        (folder/'scene-overview.json').write_text(json.dumps({'renderer':'native mjlab OffscreenRenderer',
            'scope':'static geometry inspection; no dynamics replay','frame':int(i),'orbit_frames':frames,
            'geometry_changed':False,'trajectories_changed':False},indent=2)+'\n')
        print(folder/'scene-orbit.mp4',flush=True)
    finally:
        if writer is not None:writer.close()
        if renderer is not None:renderer.close()
        demo.env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);a=p.parse_args();render(a.run)
