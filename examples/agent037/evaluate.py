"""Read-only scoring of the 1 Hz Aura 037 route against rendered reference layers."""

import argparse
import hashlib
import json
import os
from contextlib import closing
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("EGL_PLATFORM", "surfaceless")
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "runs/aura037"
SIZE = (512, 288)
VIDEO_SIZE = (1536, 400)
LABELS = ("shell", "object", "observed_unclassified", "miss")
MISS = 3


def read(path):
    return json.loads(path.read_bytes())


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def reference(t, index):
    key = f"{5 * t:05d}.png"
    raw = SOURCE / "ego" / key
    layers = SOURCE / "layers" / f"{index:05d}.png"
    depth = SOURCE / "score-only-depth" / layers.name
    frame = read(raw.with_suffix(".json"))["frame"]
    for p in (raw, layers, depth):
        meta = read(p.with_suffix(".json"))
        if meta["t"] != t or meta["frame"] != frame:
            raise ValueError(f"Reference timestamp or frame mismatch at {p}")
    with Image.open(raw) as im:
        rgb = np.asarray(im.convert("RGB").resize(SIZE, Image.Resampling.LANCZOS))
    with Image.open(layers) as im:
        # In the full, occlusion-aware mask, floor and walls/ceiling are red and
        # green. Furniture, props and the avatar are blue, cyan and magenta.
        blue = im.getchannel("B").resize(SIZE, Image.Resampling.NEAREST)
        obj = np.asarray(blue) >= 128
    with Image.open(depth) as im:
        rg = np.asarray(im)
        if im.size != SIZE or im.mode != "RGBA" or not (rg[..., 3] == 255).all():
            raise ValueError(f"Expected complete reference depth at {depth}")
        z = (256 * rg[..., 0].astype(np.float64) + rg[..., 1]) / 1000.0
        if not (z > 0).all():
            raise ValueError(f"Zero reference depth at {depth}")
    return key, rgb, obj, z, {p.parent.name: sha256(p) for p in (raw, layers, depth)}


def render(model, data, renderer, options, pose):
    cam = model.camera("ego")
    if not np.isclose(np.linalg.norm(pose["quat"]), 1) or not 0 < pose["fovy"] < 180:
        raise ValueError("Expected unit camera quaternion and perspective field of view")
    cam.pos[:] = pose["pos"]
    cam.quat[:] = pose["quat"]
    cam.fovy[0] = pose["fovy"]
    data.qpos[:] = model.qpos0
    if "door" in pose and mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "fridge_hinge") >= 0:
        data.joint("fridge_hinge").qpos[0] = pose["door"]
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera="ego", scene_option=options)
    rgb = renderer.render()
    renderer.enable_depth_rendering()
    z = renderer.render()
    renderer.disable_depth_rendering()
    renderer.enable_segmentation_rendering()
    seg = renderer.render()
    renderer.disable_segmentation_rendering()
    hit = (seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM) & (seg[..., 0] >= 0)
    group = np.full(hit.shape, MISS, dtype=np.uint8)
    group[hit] = model.geom_group[seg[..., 0][hit]]
    if np.any(group[hit] >= MISS) or not np.all(np.isfinite(z[hit]) & (z[hit] > 0)):
        raise ValueError("Unexpected visual group or nonpositive/nonfinite view depth")
    return rgb, group, z


def measure(rgb, obj, z, native, group, predicted_z):
    hit = group != MISS
    error = np.abs(predicted_z - z)
    good = hit & (error <= 0.10)
    color = np.abs(native.astype(np.int16) - rgb)
    confusion = np.bincount((4 * obj + group).ravel(), minlength=8).reshape(2, 4)
    counts = {
        "confusion": confusion,
        "good": np.array([np.count_nonzero(good & mask) for mask in (~obj, obj)]),
        "rgb": color.sum(),
        "rgb_hits": color[hit].sum(),
    }
    return counts, error[hit], error


def summarize(records):
    if not records:
        return None
    counts = {k: sum(c[k] for c, _ in records) for k in records[0][0]}
    errors = np.concatenate([e for _, e in records])
    hits = errors.size
    pixels = int(counts["confusion"].sum())
    stats = {
        "frames": len(records),
        "pixels": pixels,
        "coverage": hits / pixels,
        "depth_within_10cm": float(counts["good"].sum() / pixels),
        "depth_mae_hit_m": float(errors.mean()) if hits else None,
        "depth_rmse_hit_m": float(np.sqrt(np.mean(errors**2))) if hits else None,
        "depth_p50_hit_m": float(np.median(errors)) if hits else None,
        "depth_p90_hit_m": float(np.percentile(errors, 90)) if hits else None,
        "rgb_mae_255": float(counts["rgb"] / (3 * pixels)),
        "rgb_mae_hit_255": float(counts["rgb_hits"] / (3 * hits)) if hits else None,
        "by_reference": {},
    }
    for i, label in enumerate(("shell", "object")):
        row = counts["confusion"][i]
        n = int(row.sum())
        stats["by_reference"][label] = {
            "pixels": n,
            "predicted_pixels": dict(zip(LABELS, row.tolist(), strict=True)),
            "misclassified_fraction": float(row[1 - i] / n) if n else None,
            "depth_within_10cm": float(counts["good"][i] / n) if n else None,
        }
    return stats


def montage(t, rgb, native, group, error, stats, registered):
    palette = [(47, 198, 165), (251, 192, 88), (225, 77, 78), (102, 83, 179)]
    diag = np.full_like(rgb, palette[3])
    for color, bound in zip(palette[2::-1], (np.inf, 0.5, 0.1), strict=True):
        diag[(group != MISS) & (error <= bound)] = color
    im = Image.new("RGB", VIDEO_SIZE, "#101b29")
    draw = ImageDraw.Draw(im)
    bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 21)
    font = ImageFont.truetype("DejaVuSans.ttf", 18)
    coverage = f"{stats['coverage']:.1%} coverage" if registered else "camera missing"
    titles = (
        f"Aura 037    /    RGB     {t:03d} s",
        f"MuJoCo    /    {coverage}",
        f"View depth    /    {stats['depth_within_10cm']:.1%} within 10 cm",
    )
    for x, title, picture in zip((0, 512, 1024), titles, (rgb, native, diag), strict=True):
        draw.text((x + 16, 14), title, font=bold, fill="white")
        im.paste(Image.fromarray(picture), (x, 54))
    draw.text((16, 360), "Same-route replay    /    1 Hz    /    Misses count as failures", font=font, fill="#c2cfe0")
    for i, text in enumerate(("0–10 cm", ">10–50 cm", ">50 cm", "No hit")):
        x = 866 + 169 * i
        draw.rectangle((x, 364, x + 16, 380), fill=palette[i])
        draw.text((x + 25, 360), text, font=font, fill="white")
    return im


def evaluate(run, out):
    times = read(ROOT / "data/aura-ego/measure.json")["times"]
    cameras = read(run / "cameras.json")
    model = mujoco.MjModel.from_xml_path(str(run / "scene.xml"))
    data = mujoco.MjData(model)
    options = mujoco.MjvOption()
    options.geomgroup[:] = [1, 1, 1, 0, 0, 0]
    out.mkdir(parents=True, exist_ok=True)
    frames = out / "native"
    frames.mkdir()
    video = imageio_ffmpeg.write_frames(
        str(out / "comparison.mp4"),
        VIDEO_SIZE,
        fps=5,
        codec="libx264",
        quality=None,
        output_params=["-crf", "16", "-movflags", "+faststart", "-threads", "3"],
    )
    rows, records, registered = [], [], []
    with closing(video), mujoco.Renderer(model, 288, 512, max_geom=max(10000, model.ngeom + 100)) as renderer:
        video.send(None)
        for t in range(112):
            key, rgb, obj, z, hashes = reference(t, times.index(t))
            pose = cameras.get(key)
            if pose is None:
                native = np.zeros_like(rgb)
                group = np.full(z.shape, MISS, dtype=np.uint8)
                predicted_z = np.zeros_like(z)
            else:
                native, group, predicted_z = render(model, data, renderer, options, pose)
                Image.fromarray(native).save(frames / key)
            counts, errors, error = measure(rgb, obj, z, native, group, predicted_z)
            records.append((counts, errors))
            if pose is not None:
                registered.append(records[-1])
            stats = summarize(records[-1:])
            rows.append(dict(t=t, camera=key, registered=pose is not None, input_sha256=hashes, **stats))
            image = montage(t, rgb, native, group, error, stats, pose is not None)
            for _ in range(5):
                video.send(image.tobytes())
    metrics = {
        "scope": "Same-route replay, not independent unseen validation. No fitting or scale alignment.",
        "reference": "Rendered view depth in metres, RG packed millimetres. Edge pixels can mix samples.",
        "classes": "Full visible layers, nearest resize. Blue >= 128 includes furniture, props and avatar. "
        "Group 0 shell, 1 object, 2 unclassified, 3 hidden. Confusion rows use all reference pixels.",
        "denominators": "Pixel pooled. Missing cameras give no hits and black RGB. Depth within 10 cm "
        "counts all misses as failures. Hit statistics exclude misses.",
        "resolution": SIZE,
        "mujoco": mujoco.__version__,
        "sha256": {p.name: sha256(p) for p in (run / "scene.xml", run / "cameras.json", Path(__file__))},
        "registered_frames": len(registered),
        "all": summarize(records),
        "registered_only": summarize(registered),
    }
    for name, payload in (("frames", rows), ("metrics", metrics)):
        (out / f"{name}.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    files = [out / "metrics.json", out / "frames.json", out / "comparison.mp4", *sorted(frames.glob("*.png"))]
    (out / "SHA256SUMS").write_text("".join(f"{sha256(p)}  {p.relative_to(out)}\n" for p in files))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("eval_out", type=Path)
    args = parser.parse_args()
    evaluate(args.run_dir, args.eval_out)
