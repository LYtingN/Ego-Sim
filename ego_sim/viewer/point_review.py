"""Replay frozen multi-scene recordings with calibrated comparisons and missing-aware trajectories."""

import re
from contextlib import closing, nullcontext

import cv2
import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from ego_sim.io import read_json, sha256, write_json
from ego_sim.motion.landmarks import captures, nearest
from ego_sim.perception.texture import source_camera_transform
from ego_sim.viewer.bundle import status
from ego_sim.viewer.point_gallery import gallery
from ego_sim.viewer.point_scene import PointScene

COLORS = [(255, 192, 53), (17, 222, 236), (255, 88, 126)]
INK = (13, 25, 39)
SIZE = (1280, 720)
FPS = 12


def lens_view(camera, eye, target, fov, up):
    z = np.subtract(eye, target).astype(float)
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    rotation = np.stack((x, np.cross(z, x), z), axis=1)
    camera.pos[:] = eye
    camera.quat[:] = Rotation.from_matrix(rotation).as_quat(scalar_first=True)
    camera.fovy[0] = fov
    return rotation


def project(xyz, eye, rotation, fov, w, h):
    v = (xyz - eye) @ rotation
    f = 0.5 * h / np.tan(np.radians(fov / 2))
    pixels = v[..., :2] * [f, -f] / np.maximum(0.01, -v[..., 2:]) + [w / 2, h / 2]
    pixels[v[..., 2] >= -0.01] = np.nan
    return pixels


def trails(img, pixels):
    h, w = img.shape[:2]
    for j, col in enumerate(COLORS):
        track = pixels[:, j]
        valid = np.isfinite(track).all(1)
        for part in np.split(track, np.flatnonzero(~valid)):
            part = part[np.isfinite(part).all(1)]
            if len(part) > 1:
                pts = part.round().astype(np.int32)
                cv2.polylines(img, [pts], False, INK, 5, cv2.LINE_AA)
                cv2.polylines(img, [pts], False, col, 3, cv2.LINE_AA)
    for xy, col in zip(pixels[-1], COLORS, strict=True):
        if np.isfinite(xy).all() and 0 <= xy[0] < w and 0 <= xy[1] < h:
            for rad, color in [(11, INK), (9, (255, 255, 255)), (7, col)]:
                cv2.circle(img, tuple(xy.round().astype(int)), rad, color, -1, cv2.LINE_AA)


def reference_frame(scene, key, mode=None):
    raw = scene.folder.parent / "capture/images" / f"{key:06d}.jpg"
    source = cv2.imread(str(raw))
    if source is None:
        raise ValueError(f"Unreadable image {raw}")
    size = (scene.w, scene.h)
    transform = source_camera_transform(
        source.shape[1::-1], size, scene.cfg["replay"].get("source_preprocessing", mode)
    )
    valid = cv2.warpAffine(np.ones(source.shape[:2], np.uint8), transform[:2], size, flags=cv2.INTER_NEAREST) > 0
    return cv2.warpAffine(source, transform[:2], size)[:, :, ::-1].copy(), valid


def compare(scene, r, key, index, mode):
    source, valid = reference_frame(scene, key, mode)
    scene.set_frame(index)
    r.update_scene(scene.data, camera="ego", scene_option=scene.options)
    native = r.render()
    r.enable_depth_rendering()
    z = r.render()
    r.disable_depth_rendering()
    far = scene.model.stat.extent * scene.model.vis.map.zfar
    hit = (z > 0) & (z < far * 0.999)
    return (
        source,
        native,
        dict(coverage=float(hit[valid].mean()), rgb_mae=float(np.abs(source.astype(float) - native)[valid].mean())),
    )


def frame_layout(title, points, rotate):
    base = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(base)
    small, regular, bold = [ImageFont.truetype("NotoSansCJK-Regular.ttc", i, index=2) for i in (16, 18, 23)]
    draw.text((22, 10), title, font=bold, fill="white")
    draw.text((1255, 15), "EGO–SIM     /     3 POINTS", font=regular, anchor="ra", fill="#a3bacf")
    draw.text((20, 654), "原始采样画面与同一时刻的相机回放", font=small, fill="#a9bdcd")
    draw.text((1260, 654), "轨迹按参考时间播放，缺失时隐藏", font=small, anchor="ra", fill="#a9bdcd")

    def panel(source, native):
        frame = base.copy()
        for j, (img, title) in enumerate([(source, "实拍"), (native, "仿真第一视角")]):
            if rotate:
                img = np.rot90(img, -1)
            rgb = Image.fromarray(img)
            rgb.thumbnail((496, 285), Image.Resampling.LANCZOS)
            if rgb.width < 496 and rgb.height < 285:
                factor = min(496 / rgb.width, 285 / rgb.height)
                rgb = rgb.resize((round(rgb.width * factor), round(rgb.height * factor)))
            y = 58 + j * 297
            frame.paste(rgb, (16 + (496 - rgb.width) // 2, y + (285 - rgb.height) // 2))
            label = ImageDraw.Draw(frame)
            label.rounded_rectangle((22, y + 6, 43 + len(title) * 17, y + 33), 6, fill=INK)
            label.text((32, y + 6), title, font=small, fill="white")
        return frame

    def compose(f, img, i, stamp):
        frame = f.copy()
        frame.paste(Image.fromarray(img), (524, 58))
        d = ImageDraw.Draw(frame)
        for j, text in enumerate(("头部相机", "左手掌心", "右手掌心")):
            x = 548 + 134 * j
            valid = points.valid[i, j]
            d.ellipse((x, 660, x + 12, 672), fill=COLORS[j] if valid else "#63717b")
            d.text((x + 21, 652), text + ("" if valid else " 缺失"), font=small, fill="white" if valid else "#9da7ad")
        d.text(
            (650, 15),
            f"采样 {stamp:.2f} s     /     轨迹 {points.t[i]:.2f} s",
            font=regular,
            anchor="ma",
            fill="#bcd2dc",
        )
        d.rectangle((0, 698, 1279, 702), fill="#344555")
        d.rectangle((0, 698, 1279 * (points.t[i] - points.t[0]) / (points.t[-1] - points.t[0]), 702), fill="#73daca")
        return frame

    return panel, compose


def render(s, view, dest, preview=False):
    dest.mkdir(parents=True, exist_ok=False)
    points = s.points
    t = points.t
    keys, stamps, indices = captures(s.episode)
    if len(keys) < 4 or len(t) < 2:
        raise ValueError("Review requires at least four captures and a trajectory")
    points.write_csv(dest / "points.csv")
    panel, compose = frame_layout(view["label"], points, view.get("rotate", False))
    w, h = 740, 582
    eye = np.asarray(view["eye"])
    angle = view["fov"]
    # Use the existing ego slot for both views. Restore all optical calibration before scoring.
    cam = s.model.camera("ego")
    old_size = s.model.cam_sensorsize[cam.id].copy()
    old_fovy = cam.fovy.copy()
    matrix = lens_view(cam, eye, view["target"], angle, view.get("up", [0, 0, 1]))
    cam.fovy[:] = old_fovy
    pixels = project(points.xyz, eye, matrix, angle, w, h)
    inside = np.isfinite(pixels).all(-1) & ((pixels >= 0) & (pixels < [w, h])).all(-1)
    schedule = t[0] + np.arange(round((t[-1] - t[0]) * FPS) + 1) / FPS
    timeline = nearest(t, schedule)
    shot = nearest(stamps, schedule)
    choices = np.unique(np.linspace(0, len(stamps) - 1, 4).round().astype(int))
    results = []
    stills = []
    with mj.Renderer(s.model, s.h, s.w) as ego, mj.Renderer(s.model, h, w) as orbit:
        # EGL contexts switch on render. mjvScene state is private to each renderer.
        def outside(i):
            s.set_frame(i)
            s.model.cam_sensorsize[cam.id][:] = 0
            lens_view(cam, eye, view["target"], angle, view.get("up", [0, 0, 1]))
            mj.mj_camlight(s.model, s.data)
            outside_options = mj.MjvOption()
            outside_options.geomgroup[:] = s.options.geomgroup
            outside_options.sitegroup[:] = s.options.sitegroup
            if view.get("cutaway"):
                outside_options.geomgroup[0] = 0
            orbit.update_scene(s.data, camera="ego", scene_option=outside_options)
            img = orbit.render()
            s.model.cam_sensorsize[cam.id][:] = old_size
            cam.fovy[:] = old_fovy
            trails(img, pixels[np.searchsorted(t, t[i] - 1.65) : i + 1])
            return img

        writer = (
            nullcontext()
            if preview
            else closing(
                imageio_ffmpeg.write_frames(
                    str(dest / "replay.mp4"),
                    SIZE,
                    fps=FPS,
                    codec="libx264",
                    quality=None,
                    output_params=["-crf", "18", "-threads", "2", "-movflags", "+faststart"],
                )
            )
        )
        with writer as video:
            if video is not None:
                video.send(None)
            previous = -1
            for j in choices if preview else range(len(keys)):
                i = int(indices[j])
                a, b, info = compare(s, ego, keys[j], i, view.get("source_preprocessing"))
                results.append(
                    dict(capture=int(keys[j]), time=float(stamps[j]), index=i, delta_s=float(t[i] - stamps[j]), **info)
                )
                frame = panel(a, b)
                if j in choices:
                    im = compose(frame, outside(i), i, stamps[j])
                    stills.append(np.array(im.resize((640, 360))))
                if video is not None:
                    lo, hi = np.searchsorted(shot, [j, j + 1])
                    for k in timeline[lo:hi]:
                        if k != previous:
                            ext = outside(k)
                            previous = k
                        video.send(compose(frame, ext, k, stamps[j]).tobytes())
        Image.fromarray(np.vstack([np.hstack(stills[:2]), np.hstack(stills[2:])])).save(
            dest / "preview.jpg", quality=92
        )
    summary = dict(
        samples=len(t),
        start_s=float(t[0]),
        end_s=float(t[-1]),
        points=points.summary(),
        captures=len(results),
        outside_view=(points.valid & ~inside).sum(0).tolist(),
        video_frames=0 if preview else len(timeline),
        coverage=float(np.mean([v["coverage"] for v in results])),
        rgb_mae=float(np.mean([v["rgb_mae"] for v in results])),
        max_time_error_s=float(max(abs(v["delta_s"]) for v in results)),
    )
    write_json(dest / "frames.json", results)
    write_json(dest / "metrics.json", summary)
    return summary


def slug(name):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise ValueError("Invalid review ID")
    return name


def snapshot(base, view):
    result = source_snapshot(base, view)
    if "world" in view:
        from ego_sim.worlds.cli import verify

        world = (base / view["world"]).resolve()
        artifacts = verify(world)
        if read_json(world / "provenance.json")["source"] != result:
            raise ValueError("Authored world and replay refer to different sources")
        result = dict(source=result, world=artifacts)
    return result


def source_snapshot(base, view):
    if "bundle" in view:
        root = (base / view["bundle"]).resolve()
        digest = sha256(root / "bundle.json")
        report = status(root)
        if not report["complete"] or sha256(root / "bundle.json") != digest:
            raise ValueError("Incomplete or changing bundle")
        return dict(bundle_sha256=digest, episodes=report["episodes"])
    folder = (base / view["scene"]).resolve()
    env = (base / view["environment"]).resolve()
    files = {f"env/{p.relative_to(env)}": p for p in env.rglob("*") if p.is_file()}
    files.update({p: folder / p for p in ["scene.json", "episode.npz"]})
    files.update({f"images/{p.name}": p for p in (folder.parent / "capture/images").glob("*.jpg")})
    return dict(files={k: sha256(p) for k, p in files.items()})


def review(request, output, preview=False):
    """Render all episodes and bind diagnostics to their inputs."""
    base = request.resolve().parent
    views = read_json(request)
    ids = [slug(v["id"]) for v in views]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected unique scenes")
    for view in views:
        for key in ("bundle", "scene", "environment", "world"):
            if key in view:
                root = (base / view[key]).resolve()
                if output.resolve().is_relative_to(root.parent if key == "scene" else root):
                    raise ValueError("Output inside source")
    inputs = {v["id"]: snapshot(base, v) for v in views}
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for view in views:
        sid = view["id"]
        before = inputs[sid]
        write_json(output / f"{sid}-inputs.json", before)
        if "bundle" in view:
            bundle = (base / view["bundle"]).resolve()
            episodes = {
                slug(row["id"]): bundle / row["scene"] for row in read_json(bundle / "gallery.json")["episodes"]
            }
            env = None
        else:
            scene = (base / view["scene"]).resolve()
            episodes = {slug(scene.parent.name): scene}
            env = (base / view["environment"]).resolve()
        for name, folder in episodes.items():
            path = f"{sid}/{name}"
            print(path, flush=True)
            label = view["label"] + (f"   {name}" if len(episodes) > 1 else "")
            authored = (base / view["world"]).resolve() if "world" in view else None
            metrics = render(PointScene(folder, env, authored), dict(view, label=label), output / path, preview)
            rows.append(dict(path=path, label=label, **metrics))
        if before != snapshot(base, view):
            raise ValueError(f"Source changed during replay: {sid}")
    write_json(output / "request.json", views)
    write_json(
        output / "runtime.json",
        dict(
            request_sha256=sha256(request),
            mujoco=mj.__version__,
            opencv=cv2.__version__,
            numpy=np.__version__,
            fps=FPS,
            preview=preview,
        ),
    )
    write_json(output / "summary.json", rows)
    gallery(output, rows)
    return rows
