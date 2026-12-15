"""Show the measured arm rollout from two cameras. No scoring takes place in this player."""

import sys
from pathlib import Path

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .scara import ArmTask
from .tour import shot


def render(world, run, out, preview=False):
    task = ArmTask(world / "scene.xml")
    m, d = task.model, task.data
    cam = m.camera("ego")
    trace = np.load(run / "trace.npz")
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 20)
    small = ImageFont.truetype("DejaVuSans.ttf", 17)
    if preview:
        sheet = Image.new("RGB", (880, 3 * 371))
    else:
        enc = imageio_ffmpeg.write_frames(
            str(out),
            (1280, 540),
            fps=25,
            quality=None,
            codec="libx264",
            macro_block_size=1,
            output_params=["-crf", "16", "-movflags", "+faststart", "-threads", "3"],
        )
        enc.send(None)
    views = [((-0.87, 3.07, 2.031), (0.87, 3.72, 0.623), 53), ((0.367, 3.888, 1.411), (1.117, 3.39, 0.747), 58)]
    with mj.Renderer(m, 420, 640, max_geom=6000) as r:
        for k, q in enumerate(trace["qpos"]):
            if preview and k not in [0, 87, 179]:
                continue
            d.qpos[:] = q
            im = Image.new("RGB", (1280, 540), "#0f1c2c")
            for j, (eye, at, fov) in enumerate(views):
                shot(cam, eye, at, fov)
                mj.mj_forward(m, d)
                r.update_scene(d, camera="ego")
                im.paste(Image.fromarray(r.render()), (j * 640, 56))
            draw = ImageDraw.Draw(im)
            draw.text((22, 15), "AURA 037     /     THREE-JOINT ARM", font=font, fill="white")
            draw.text((666, 15), "PASSIVE DOOR     /     HOOK CONTACT", font=font, fill="#afe4cf")
            draw.text(
                (20, 493),
                f"MuJoCo    /    learned controller replay     /    reset 200      {0.04 * (k + 1):04.2f} s",
                font=small,
            )
            angle = np.degrees(trace["angle"][k])
            draw.rectangle((660, 497, 1080, 511), fill="#354b5f")
            if angle > 0:
                draw.rectangle((660, 497, 660 + 420 * angle / 103, 511), fill="#64cbb2")
            draw.text((1103, 488), f"{angle:05.1f} deg", font=font)
            if preview:
                sheet.paste(im.resize((880, 371)), (0, [0, 87, 179].index(k) * 371))
            else:
                enc.send(im.tobytes())
    if preview:
        sheet.save(out)
    else:
        enc.close()


if __name__ == "__main__":
    render(*map(Path, sys.argv[1:4]), preview="--preview" in sys.argv)
