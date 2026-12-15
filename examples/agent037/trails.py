"""Native MJCF cutaway and screen-space head/palm paths. No avatar or controller."""

import argparse
import json
import xml.etree.ElementTree as ET
from contextlib import closing
from pathlib import Path

import cv2
import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

from ego_sim.worlds.cli import digest, verify

from .tour import shot

FPS = 20
W, H = 960, 640
COLORS = [(255, 192, 53), (17, 222, 236), (255, 88, 126)]
INK = (14, 28, 42)
STAGES = [
    (0, "入口"),
    (8, "水槽"),
    (16, "冰箱取瓶"),
    (25, "前往衣架"),
    (33, "取衣"),
    (38, "折叠"),
    (47, "沙发区"),
    (55, "搬运纸卷"),
    (61, "休息区"),
    (72, "穿过实验室"),
    (85, "桌面书写"),
    (99, "返回入口"),
]


def paths(world, tracks):
    files = verify(world)
    meta = json.loads((tracks / "tracks.json").read_text())
    if (
        meta["scene"] != files["scene.xml"]
        or meta["cameras"] != files["cameras.json"]
        or digest(tracks / "tracks.npz") != meta["tracks"]
    ):
        raise ValueError("Mismatched scene or trajectory")
    series = np.load(tracks / "tracks.npz")
    poses = json.loads((world / "cameras.json").read_text())
    xyz = series["xyz"]
    if xyz.shape != (len(poses), 3, 3) or not np.isfinite(xyz).all():
        raise ValueError("Invalid waypoints")
    stamps = np.arange(len(xyz)) / meta["fps"]
    ts = np.arange(round(stamps[-1] * FPS) + 1) / FPS

    def interp(x):
        data = x.reshape(len(x), -1)
        return np.column_stack([np.interp(ts, stamps, column) for column in data.T]).reshape(len(ts), *x.shape[1:])

    points = interp(xyz)
    targets = {"door": interp(np.array([poses[f"{i:05d}.png"]["door"] for i in range(len(xyz))]))}
    for name in ("fridge_bottle", "henley", "rolls", "redpen"):
        key = series[name]
        values = interp(key)
        values[:, 3:7] = Slerp(stamps, Rotation.from_quat(key[:, 3:7]))(ts).as_quat()
        targets[name] = values
    return ts, points, targets


def display_model(world):
    # Only the private preview copy is kinematic. Keep the edited MJCF and its controls intact.
    tree = ET.parse(world / "scene.xml")
    for name in ("henley", "rolls"):
        tree.find(f".//body[@name='{name}']").set("mocap", "true")
    stylus = ET.SubElement(tree.find("worldbody"), "body", name="draw_stylus", mocap="true")
    for z, radius, half, color in [(0, 0.006, 0.058, "0.94 0.95 1 1"), (-0.047, 0.007, 0.018, "0.8 .06 .13 1")]:
        ET.SubElement(
            stylus,
            "geom",
            type="cylinder",
            size=f"{radius} {half}",
            pos=f"0 0 {z}",
            rgba=color,
            contype="0",
            conaffinity="0",
        )
    assets = {p.name: p.read_bytes() for p in world.glob("*.png")}
    model = mj.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"), assets=assets)
    for i in range(model.ngeom):
        if model.geom(i).name.startswith(("lid", "light", "vent", "acoustic", "joist", "bulkhead")):
            model.geom_group[i] = 5
    model.vis.quality.offsamples = 2
    return model


def overlay(image, pixels, radius=10):
    # Draw on top so trails remain visible behind obstructions.
    for j, color in enumerate(COLORS):
        a = pixels[:, j].round().astype("int32")
        if len(a) > 1:
            cv2.polylines(image, [a], False, INK, 6, cv2.LINE_AA)
            cv2.polylines(image, [a], False, color, 3, cv2.LINE_AA)
    for j, color in enumerate(COLORS):
        p = tuple(pixels[-1, j].round().astype(int))
        for rad, tint in [(radius + 3, INK), (radius + 1, (255, 255, 255)), (radius - 1, color)]:
            cv2.circle(image, p, rad, tint, -1, cv2.LINE_AA)


def project(xyz, cam):
    rotation = Rotation.from_quat(np.roll(cam.quat, -1)).as_matrix()
    v = (xyz - cam.pos) @ rotation
    f = H * 0.5 / np.tan(np.deg2rad(cam.fovy[0] / 2))
    return v[..., :2] * [f, -f] / np.maximum(0.1, -v[..., 2:]) + [W / 2, H / 2]


def font(size):
    return ImageFont.truetype("NotoSansCJK-Regular.ttc", size, index=2)


def layout(xyz, ts, minimap):
    base = Image.new("RGB", (1280, 720), INK)
    draw = ImageDraw.Draw(base)
    regular, small, big = font(18), font(15), font(24)
    white = "#f2f6ff"
    muted = "#9cb4c4"
    draw.text((24, 16), "EGO–SIM    /    037", font=big, fill=white)
    draw.text((238, 21), "第一视角 RGB    ·    三点轨迹", font=regular, fill=muted)
    draw.text((981, 85), "全程路线", font=regular, fill=white)
    draw.text((1255, 88), "俯视", font=small, fill=muted, anchor="ra")
    base.paste(minimap, (980, 122))
    draw.text((981, 388), "高度", font=regular, fill=white)
    draw.text((1255, 391), "米   /   假设尺度", font=small, fill=muted, anchor="ra")
    X = 980 + np.arange(len(ts)) * 276 / (len(ts) - 1)
    Y = 553 - xyz[:, :, 2] * 67
    for h in (0, 1, 2):
        draw.line((980, 553 - h * 67, 1257, 553 - h * 67), fill="#374957")
    for j, color in enumerate(COLORS):
        draw.line(list(zip(X, Y[:, j], strict=True)), fill=color, width=1)
    for j, title in enumerate(["头部相机", "左手掌心", "右手掌心"]):
        x = 992
        y = 576 + 32 * j
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=COLORS[j])
        draw.text((1012, y - 14), title, font=regular, fill=white)
    draw.text((980, 672), "双手深度由动作先验推断", font=small, fill=muted)

    def add(i, img, xy):
        frame = base.copy()
        frame.paste(Image.fromarray(img), (0, 64))
        draw = ImageDraw.Draw(frame)
        stage = max(j for j, (t, _) in enumerate(STAGES) if t <= ts[i])
        draw.text((620, 18), f"{stage + 1:02d}    {STAGES[stage][1]}", font=regular, fill=white)
        draw.text((1256, 18), f"{ts[i]:06.2f}    /    {ts[-1]:.2f}  s", font=regular, anchor="ra", fill=white)
        draw.line((X[i], 419, X[i], 554), fill=white, width=2)
        if i > 0:
            draw.line(list(map(tuple, xy[: i + 1 : 4])) + [tuple(xy[i])], fill="#f59523", width=3)
        x, y = xy[i]
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=COLORS[0], outline=INK, width=2)
        for j in range(3):
            draw.text((1254, 562 + 32 * j), f"{xyz[i, j, 2]:.2f} m", font=regular, fill=COLORS[j], anchor="ra")
        draw.rectangle((0, 711, 1280 * i / (len(ts) - 1), 715), fill="#66d6cb")
        return frame

    return add


def render(world, tracks, out, preview=False):
    ts, xyz, targets = paths(world, tracks)
    out.mkdir(exist_ok=False, parents=True)
    m = display_model(world)
    opt = mj.MjvOption()
    opt.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    d = mj.MjData(m)
    cam = m.camera("ego")
    focus = gaussian_filter1d(xyz.mean(axis=1), 0.36 * FPS, axis=0)
    # Change the observation azimuth only between work areas.
    angles = np.interp(
        ts,
        [0, 6, 12, 24, 35, 41, 54, 70, 76, 83, 98, 107, 112.4],
        [135, 135, 188, 188, 172, 269, 351, 351, 300, 218, 218, 156, 156],
    )
    angles = np.radians(gaussian_filter1d(angles, 0.9 * FPS))
    length = np.interp(
        ts,
        [0, 8, 13, 25, 30, 34, 46, 49, 55, 61, 67, 83, 87, 98, 102, 112.4],
        [3.2, 3.2, 1.94, 1.94, 3.5, 2.05, 1.91, 2.8, 1.92, 1.92, 3.6, 3.4, 1.61, 1.61, 3.3, 3.3],
    )
    eye = focus + length[:, None] * np.stack(
        (np.cos(angles) * 0.73, np.sin(angles) * 0.73, np.full(len(ts), 0.8)), axis=1
    )
    eye[:, :2] = np.clip(eye[:, :2], [-10, -0.54], [1.91, 9.65])
    eye[:, 2] = np.maximum(eye[:, 2], focus[:, 2] + length * 0.8)
    cloth = m.body("henley")
    garment = np.where(m.geom_bodyid == cloth.id)[0]
    initial = m.geom_pos[garment].copy()
    meshes = {}
    for g in garment:
        j = m.geom_dataid[g]
        if j >= 0:
            s = slice(m.mesh_vertadr[j], m.mesh_vertadr[j] + m.mesh_vertnum[j])
            meshes[j] = (s, m.mesh_vert[s].copy(), Rotation.from_quat(np.roll(m.geom_quat[g], -1)).as_matrix())
    pen = targets["redpen"]
    with mj.Renderer(m, H, W, max_geom=m.ngeom + 100) as renderer:

        def view():
            mj.mj_forward(m, d)
            renderer.update_scene(d, camera="ego", scene_option=opt)
            return renderer.render()

        mid = np.array([-4.105, 4.60, 0.0])
        shot(cam, mid + [0, -0.001, 45], mid, 14.3)
        overview = view()
        xy = project(xyz[:, 0], cam)
        xy = (xy - [W / 2 - H / 2 - 32, 0]) * [280 / 704, 254 / H] + [980, 122]
        mini = Image.fromarray(overview[:, 128:832]).resize((280, 254), Image.Resampling.LANCZOS)
        compose = layout(xyz, ts, mini)

        def snapshot(i):
            d.joint("fridge_hinge").qpos[0] = targets["door"][i]
            d.joint("fridge_bottle_free").qpos[:3] = targets["fridge_bottle"][i, :3]
            holder = m.body("draw_stylus").mocapid[0]
            d.mocap_pos[holder] = pen[i, :3]
            d.mocap_quat[holder] = np.roll(pen[i, 3:7], 1)
            for name in ("henley", "rolls"):
                pose = targets[name][i]
                j = m.body(name).mocapid[0]
                d.mocap_pos[j] = pose[:3]
                d.mocap_quat[j] = np.roll(pose[3:7], 1)
            scale = targets["henley"][i, 7:]
            m.geom_pos[garment] = initial * scale
            if 34 <= ts[i] <= 47 or preview:
                for j, (s, v, r) in meshes.items():
                    m.mesh_vert[s] = (v @ r.T * scale) @ r
                    mj.mjr_uploadMesh(m, renderer._mjr_context, int(j))
            shot(cam, eye[i], focus[i], 48)
            img = view()
            overlay(img, project(xyz[max(0, i - int(1.7 * FPS)) : i + 1], cam))
            return compose(i, img, xy)

        if preview:
            for t in [0, 5, 14, 20, 22, 35, 42, 51, 58, 65, 78, 91, 105, 112]:
                snapshot(t * FPS).save(out / f"{t}.jpg", quality=91)
            return
        path = out / "three-points.mp4"
        with closing(
            imageio_ffmpeg.write_frames(
                str(path),
                (1280, 720),
                fps=FPS,
                codec="libx264",
                quality=None,
                output_params=["-crf", "17", "-movflags", "+faststart", "-threads", "2"],
            )
        ) as video:
            video.send(None)
            for i in range(len(ts)):
                video.send(snapshot(i).tobytes())
                if i % 200 == 0:
                    print(i, len(ts), flush=True)
        (out / "render.json").write_text(
            json.dumps(
                dict(
                    video=digest(path),
                    source=digest(Path(__file__)),
                    tracks=digest(tracks / "tracks.npz"),
                    frames=len(ts),
                    fps=FPS,
                    scope="Kinematic illustration, trails drawn through occluders",
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("world", "tracks", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--preview", action="store_true")
    a = parser.parse_args()
    render(a.world, a.tracks, a.out, a.preview)
