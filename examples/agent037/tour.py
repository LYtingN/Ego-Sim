"""Native offscreen walkthrough, followed by a live contact-driven simulator sequence."""

import sys
from pathlib import Path

import imageio_ffmpeg as ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from .task import HandleTask, command


def shot(cam, pos, at, fovy):
    back = np.subtract(pos, at)
    back /= np.linalg.norm(back)
    side = np.cross([0, 0, 1], back)
    side /= np.linalg.norm(side)
    cam.pos[:] = pos
    cam.quat[:] = np.roll(Rotation.from_matrix(np.array([side, np.cross(back, side), back]).T).as_quat(), 1)
    cam.fovy[0] = fovy


def render(scene, out, preview=False):
    task = HandleTask(scene)
    a, d = task.model, task.data
    cam = a.camera("ego")
    roof = [i for i in range(a.ngeom) if a.geom(i).name.startswith(("lid", "light", "vent", "bulkhead"))]
    # These editorial views never enter the coverage evaluation.
    w, h = (640, 360) if preview else (960, 540)
    ratio = w / 960
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", round(21 * ratio))
    small = ImageFont.truetype("DejaVuSans.ttf", round(16 * ratio))
    shots = [
        ("01    /    ROOM PLAN", (-7.2, -6.3, 16.2), (-3.6, -5.5, 16.6), (-4.1, 4.54, 0.24), 46),
        ("02    /    LAB", (-0.04, 0.17, 1.79), (-0.56, 2.05, 1.68), (-3.08, 6.23, 1.19), 52),
        ("03    /    LOUNGE", (-5.04, 2.17, 1.63), (-6.57, 2.05, 1.34), (-7.878, 0.813, 0.612), 57),
        ("04    /    WORKCELL", (-3.53, 7.09, 1.52), (-1.931, 6.87, 1.55), (-0.555, 6.96, 0.93), 46),
        ("05    /    KITCHEN", (-0.825, 3.61, 1.64), (0.17, 3.82, 1.49), (1.619, 3.88, 0.831), 49),
        ("06    /    HANDLE CONTACT", (-0.038, 3.018, 1.427), (0.056, 3.723, 1.535), (1.28, 3.383, 0.781), 51),
    ]
    if not preview:
        enc = ffmpeg.write_frames(
            str(out),
            (w, h),
            fps=25,
            quality=None,
            codec="libx264",
            macro_block_size=1,
            output_params=["-crf", "17", "-movflags", "+faststart", "-threads", "3"],
        )
        enc.send(None)
    else:
        mosaic = Image.new("RGB", (w * 2, h * 3))
    with mj.Renderer(a, h, w, max_geom=6000) as renderer:
        for idx, (title, p, q, target, fov) in enumerate(shots):
            count = 135 if idx == 5 else 64
            a.geom_rgba[roof, 3] = 0 if not idx else 1
            task.reset()
            for i in range(count):
                if idx == 5:
                    obs = task.step(command(i))[0]
                if preview and i != (count - 1 if idx == 5 else 28):
                    continue
                t = i / (count - 1)
                u = t * t * (3 - 2 * t)
                shot(cam, (1 - u) * np.array(p) + u * np.array(q), target, fov)
                mj.mj_forward(a, d)
                renderer.update_scene(d, camera="ego")
                image = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(image, "RGBA")
                draw.rectangle((0, 0, w, round(48 * ratio)), fill=(7, 17, 34, 202))
                draw.text((20 * ratio, 10 * ratio), title, font=font, fill="white")
                draw.text(
                    (w - 19 * ratio, 13 * ratio),
                    "AURA 037    /    RGB FIT    +    INFERRED SOLIDS",
                    anchor="ra",
                    font=small,
                    fill="#abe9d3",
                )
                if idx == 5:
                    draw.rectangle((0, h - 38 * ratio, w, h), fill=(7, 17, 34, 209))
                    draw.text(
                        (20 * ratio, h - 30 * ratio),
                        f"PASSIVE HINGE     {np.degrees(obs[4]):05.1f} deg  /  CONTACT PROBE  /  NO ROBOT GRASP",
                        font=small,
                        fill="#f9d598",
                    )
                if preview:
                    mosaic.paste(image, (w * (idx % 2), h * (idx // 2)))
                else:
                    enc.send(image.tobytes())
    if not preview:
        enc.close()
    else:
        mosaic.save(out)


if __name__ == "__main__":
    render(Path(sys.argv[1]), Path(sys.argv[2]), "--preview" in sys.argv)
