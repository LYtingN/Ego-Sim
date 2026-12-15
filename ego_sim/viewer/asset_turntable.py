"""Compare the visual surface and collision proxies of a local mesh asset."""

import argparse
from contextlib import closing
from pathlib import Path

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ego_sim.io import read_npz, sha256, write_json
from ego_sim.viewer.retarget_video import add_asset


def turntable(asset, output):
    digest = sha256(asset)
    a = read_npz(asset)
    v = a["vertices"]
    extent = np.ptp(v, axis=0)
    center = v.min(0) + extent / 2
    scale = np.linalg.norm(extent)
    spec = mj.MjSpec()
    spec.visual.global_.offwidth = 640
    spec.visual.global_.offheight = 608
    spec.visual.quality.shadowsize = 3072
    spec.visual.quality.offsamples = 4
    spec.visual.headlight.ambient = [0.44] * 3
    spec.visual.headlight.diffuse = [0.58] * 3
    spec.visual.headlight.specular = [0.08] * 3
    spec.worldbody.add_light(pos=[scale, -scale, 2 * scale], dir=[-0.4, 0.4, -1], diffuse=[0.52] * 3)
    spec.worldbody.add_geom(
        type=mj.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.1 * scale],
        pos=[0, 0, -extent[2] / 2 - 0.001],
        rgba=[0.67, 0.71, 0.76, 1],
        group=1,
    )
    count = add_asset(spec, spec.worldbody.add_body(pos=-center), "part", asset)
    model = spec.compile()
    colors = [[0.04, 0.48, 0.6, 1], [0.17, 0.7, 0.63, 1], [0.07, 0.33, 0.53, 1], [0.97, 0.55, 0.21, 1]]
    for i in np.flatnonzero(model.geom_group == 3):
        model.geom_rgba[i] = colors[i % len(colors)]
    d = mj.MjData(model)
    mj.mj_forward(model, d)
    cam = mj.MjvCamera()
    cam.lookat[:] = 0
    cam.distance = 1.58 * scale
    opt = mj.MjvOption()
    output.mkdir(parents=True, exist_ok=False)
    font = ImageFont.truetype("NotoSansCJK-Regular.ttc", 22, index=2)
    base = Image.new("RGB", (1280, 720), "#0d1927")
    draw = ImageDraw.Draw(base)
    draw.text((26, 10), "01    视觉网格", fill="#edfbff", font=font)
    draw.text((665, 10), f"02    碰撞几何    /    {count} 个部件", fill="#73daca", font=font)
    dims = " × ".join(f"{x * 100:.1f}" for x in extent)
    draw.text((26, 669), f"模型包围盒    {dims} cm     ·     {len(a['faces']):,} 个三角面", fill="white", font=font)
    draw.text((1250, 669), "模型局部坐标    /    尺寸未经实测", anchor="ra", fill="#b5c7da", font=font)
    with (
        mj.Renderer(model, 608, 640) as r,
        closing(
            imageio_ffmpeg.write_frames(
                str(output / "turntable.mp4"),
                (1280, 720),
                fps=20,
                codec="libx264",
                quality=None,
                output_params=["-crf", "17", "-threads", "2", "-movflags", "+faststart"],
            )
        ) as video,
    ):
        video.send(None)
        for i in range(200):
            cam.azimuth = 35 + 1.8 * i
            cam.elevation = -29 + 5 * np.sin(2 * np.pi * i / 200)
            frame = base.copy()
            for j in range(2):
                opt.geomgroup[:] = [1 - j, 1, 0, j, 0, 0]
                r.update_scene(d, camera=cam, scene_option=opt)
                frame.paste(Image.fromarray(r.render()), (640 * j, 50))
            if i in (0, 50, 100, 150):
                frame.save(output / f"{i}.jpg", quality=94)
            video.send(frame.tobytes())
    if sha256(asset) != digest:
        raise ValueError("Asset changed during turntable render")
    write_json(
        output / "model.json",
        dict(
            asset_sha256=digest,
            visual_faces=len(a["faces"]),
            collision_parts=count,
            bounds_m=extent.tolist(),
            scope="Isolated asset preview, no contact test",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    turntable(args.asset, args.output)
