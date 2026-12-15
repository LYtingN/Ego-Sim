"""Native playback of the verified continuous hook-to-pinch trial at 25 fps."""

import sys
from contextlib import closing
from pathlib import Path

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .exhibit import contact_trace
from .tour import shot


def render(world, arm, chain, target):
    if target.exists():
        raise FileExistsError(target)
    m, trace = contact_trace(world, arm, chain)
    d = mj.MjData(m)
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
    info = ImageFont.truetype("DejaVuSans.ttf", 18)
    video = imageio_ffmpeg.write_frames(
        str(target),
        (1280, 720),
        fps=25,
        codec="libx264",
        quality=None,
        output_params=["-crf", "16", "-movflags", "+faststart", "-threads", "3"],
    )
    overview = np.array([[0.004, 2.92, 1.733], [1.01, 3.611, 0.70], [48] * 3])
    # Keep the entire state sequence, including alignment between the two actions.
    detail = np.array([[0.559, 3.661, 1.044], [1.225, 3.32, 0.691], [41] * 3])
    with closing(video), mj.Renderer(m, 576, 1280, max_geom=m.ngeom + 500) as renderer:
        video.send(None)
        for q, stats in zip(trace["qpos"], trace["stats"][::20], strict=True):
            t, angle, lift, left, right = stats[:5]
            d.qpos[:] = q
            eye, aim, fov = overview if t < 7.2 else detail
            shot(m.camera("ego"), eye, aim, fov[0])
            mj.mj_forward(m, d)
            renderer.update_scene(d, camera="ego")
            image = Image.new("RGB", (1280, 720), "#0e222a")
            image.paste(Image.fromarray(renderer.render()), (0, 60))
            draw = ImageDraw.Draw(image)
            stage = "01   LEARNED PULL" if t < 7.2 else "02   ALIGN" if t < 9.2 else "03   PINCH + LIFT"
            draw.text((24, 16), stage, font=bold, fill="#87e1ce")
            draw.text(
                (1256, 17), f"EGO-SIM     /     037      +      {t:05.2f} s", anchor="ra", font=bold, fill="white"
            )
            draw.text(
                (24, 650),
                f"Door   {np.degrees(angle):05.1f}°        Lift    {1000 * lift:05.1f} mm"
                f"        Pads    {left:.2f}  /  {right:.2f} N",
                font=bold,
                fill="white",
            )
            draw.text(
                (24, 684),
                "Two fixed manipulators    /    State feedback    /    Continuous 500 Hz MuJoCo dynamics",
                font=info,
                fill="#cddbd9",
            )
            draw.rectangle((0, 636, 1280 * t / 12.4, 640), fill="#75dfc9")
            video.send(image.tobytes())


if __name__ == "__main__":
    render(*map(Path, sys.argv[1:]))
