"""Inventory source videos and sample display-oriented frames at original PTS."""

import argparse
import math
import struct
from html import escape
from pathlib import Path

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw

from ego_sim.io import read_json, sha256, write_json

EXTENSIONS = {".mov", ".mp4", ".mkv", ".avi", ".m4v", ".webm"}


def pixel_transform(width, height, turns, target_width, target_height):
    """Raw sensor pixels -> np.rot90 display pixels -> resized pixel centers."""
    turns %= 4
    transforms = [
        np.eye(3),
        np.array([[0, 1, 0], [-1, 0, width - 1], [0, 0, 1]]),
        np.array([[-1, 0, width - 1], [0, -1, height - 1], [0, 0, 1]]),
        np.array([[0, -1, height - 1], [1, 0, 0], [0, 0, 1]]),
    ]
    dw, dh = (height, width) if turns % 2 else (width, height)
    sx, sy = target_width / dw, target_height / dh
    resize = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    return resize @ transforms[turns]


def sample(path, output, count=12, max_size=768):
    """Sample frames for source inspection."""
    digest = sha256(path)
    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir()
    rows, stamps, turns_seen = [], [], set()
    with av.open(str(path)) as reader:
        stream = reader.streams.video[0]
        stream.thread_type = "AUTO"
        ctx = stream.codec_context
        duration = (
            float(stream.duration * stream.time_base) if stream.duration else float(reader.duration / av.time_base)
        )
        if duration <= 0:
            raise ValueError("Video has no positive duration")
        if ctx.color_trc in (16, 18):
            raise ValueError("HDR source needs explicit tone mapping before RGB review")
        targets = np.linspace(0, duration * 0.97, count)
        metadata = dict(
            video=str(path.resolve()),
            video_sha256=digest,
            bytes=path.stat().st_size,
            codec=ctx.name,
            source_size=[ctx.width, ctx.height],
            declared_frames=stream.frames,
            average_rate=str(stream.average_rate),
            time_base=str(stream.time_base),
            duration_s=duration,
            color_primaries=ctx.color_primaries,
            color_trc=ctx.color_trc,
            creation_time=stream.metadata.get("creation_time"),
            time_source="decoded presentation timestamps relative to first frame",
            image_color="SDR RGB24 conversion; no color calibration",
            identity_verified=False,
            world_registration_verified=False,
            selected_for_fusion=False,
        )
        origin = None
        for index, frame in enumerate(reader.decode(video=0)):
            if frame.time is None:
                raise ValueError(f"Missing presentation timestamp at frame {index}")
            if origin is None:
                origin = frame.time
            stamp = float(frame.time - origin)
            if stamps and stamp <= stamps[-1]:
                raise ValueError("Non-increasing video timestamps")
            stamps.append(stamp)
            if len(rows) >= count or stamp + 1e-8 < targets[len(rows)]:
                continue
            if abs(frame.rotation / 90 - round(frame.rotation / 90)) > 1e-5:
                raise ValueError("Non-right-angle display rotation requires explicit resampling")
            turns = round(frame.rotation / 90) % 4
            turns_seen.add(turns)
            rgb = np.rot90(frame.to_ndarray(format="rgb24"), turns)
            h, w = rgb.shape[:2]
            scale = min(1.0, max_size / max(w, h))
            tw, th = max(1, round(w * scale)), max(1, round(h * scale))
            rgb = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA)
            dest = output / "images" / f"{len(rows):06d}.jpg"
            Image.fromarray(rgb).save(dest, quality=93)
            grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            rows.append(
                dict(
                    sample_index=len(rows),
                    source_frame=index,
                    source_pts=frame.pts,
                    time_s=stamp,
                    image=f"images/{dest.name}",
                    sha256=sha256(dest),
                    size=[tw, th],
                    raw_to_image_pixels=pixel_transform(frame.width, frame.height, turns, tw, th).tolist(),
                    sharpness_laplacian_variance=float(cv2.Laplacian(grey, cv2.CV_64F).var()),
                    sharpness_scope="relative image statistic; depends on texture and is not a calibrated blur score",
                )
            )
    if len(rows) < 2:
        raise ValueError("Need at least two distinct decoded review frames")
    if sha256(path) != digest:
        raise ValueError("Source video changed while reading")
    dt = np.diff(stamps)
    metadata.update(
        decoded_frames=len(stamps),
        first_pts_time_s=float(origin),
        last_frame_time_s=stamps[-1],
        frame_interval_min_s=float(dt.min()),
        frame_interval_max_s=float(dt.max()),
        frame_interval_median_s=float(np.median(dt)),
        rotation_quarter_turns=sorted(turns_seen),
        rows=rows,
    )
    write_json(output / "sampling.json", metadata)
    tile_w, tile_h, label_h = 384, 216, 28
    sheet = Image.new("RGB", (tile_w * 4, (tile_h + label_h) * math.ceil(len(rows) / 4)), "#18222b")
    for j, row in enumerate(rows):
        image = Image.open(output / row["image"]).convert("RGB")
        image.thumbnail((tile_w, tile_h))
        x, y = j % 4 * tile_w, j // 4 * (tile_h + label_h)
        sheet.paste(image, (x + (tile_w - image.width) // 2, y + (tile_h - image.height) // 2))
        ImageDraw.Draw(sheet).text(
            (x + 5, y + tile_h + 6), f"{path.stem} | {row['time_s']:.3f}s | frame {row['source_frame']}", fill="white"
        )
    sheet.save(output / "contact-sheet.jpg", quality=94)
    return metadata


def inventory(folder, output, known_manifest=None, count=12, max_size=768):
    """Record video metadata and sampled evidence."""
    if count < 2 or max_size < 64:
        raise ValueError("At least two samples and image size >= 64 are required")
    folder, output = folder.resolve(), output.resolve()
    if folder == output or folder in output.parents or output in folder.parents:
        raise ValueError("Output must be separate from source video directory")
    candidates = [folder] if folder.is_file() else folder.rglob("*")
    paths = sorted(p for p in candidates if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not paths:
        raise ValueError("No supported videos found")
    known = set()
    if known_manifest:
        known_cfg = read_json(known_manifest)
        for ep in known_cfg.get("episodes", []):
            if "video" in ep:
                known.add(Path(ep["video"]).name)
    output.mkdir(parents=True, exist_ok=False)
    state = dict(
        schema="ego_sim.video_inventory.v1",
        source=str(folder),
        status="processing",
        videos=[],
        code_sha256=sha256(__file__),
        known_manifest=str(known_manifest) if known_manifest else None,
        sample_count=count,
        max_image_size=max_size,
        semantic_review="pending",
    )
    try:
        for i, path in enumerate(paths):
            key = f"{i:03d}-{path.stem}"
            result = sample(path, output / key, count, max_size)
            state["videos"].append(
                dict(
                    id=key,
                    file=str(path.relative_to(folder)) if folder.is_dir() else path.name,
                    known_by_filename=path.name in known,
                    source=str(path),
                    sha256=result["video_sha256"],
                    duration_s=result["duration_s"],
                    source_size=result["source_size"],
                    decoded_frames=result["decoded_frames"],
                    sampling=f"{key}/sampling.json",
                    sheet=f"{key}/contact-sheet.jpg",
                )
            )
            write_json(output / "inventory.json", state)
            print(f"{path.name}: {result['decoded_frames']} frames checked, {len(result['rows'])} samples", flush=True)
        state["status"] = "complete"
    except BaseException as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(output / "inventory.json", state)
    render_index(output)
    return state


def render_index(output):
    """Build a local review page for the inventory."""
    state = read_json(output / "inventory.json")
    review_path = output / "evidence-review.json"
    review = read_json(review_path) if review_path.exists() else {}
    roles = {ep["file"]: ep for ep in review.get("episodes", [])}
    summary = ""
    if review:
        summary = (
            "<section><h2>本轮视觉审查</h2><ul>"
            + "".join(f"<li>{escape(x)}</li>" for x in review["observations"])
            + "</ul>"
        )
        summary += "<h2>下一步</h2><ol>" + "".join(f"<li>{escape(x)}</li>" for x in review["next_actions"]) + "</ol>"
        fit_count = sum(ep["split"] == "fit" for ep in roles.values())
        validation_count = sum(ep["split"] == "validation" for ep in roles.values())
        summary += (
            f"<p>{fit_count} 段新增视频用于后续拟合，{validation_count} "
            '段预留验证；每段保留独立时间轴和物体状态。</p><a href="evidence-review.json">'
            "完整审查、素材划分与粗时间窗</a></section>"
        )
    sections = []
    for v in state["videos"]:
        role = roles.get(v["file"], {}).get("split", "existing")
        label = {"fit": "拟合候选", "validation": "预留验证", "existing": "已有视频"}.get(role, role)
        sections.append(
            f"<section><h2>{escape(v['file'])} · {escape(label)}</h2>"
            f"<p>{v['duration_s']:.2f}s · {v['source_size']} "
            f'· 解码 {v["decoded_frames"]} 帧</p><a href="{escape(v["sheet"])}">'
            f'<img src="{escape(v["sheet"])}"></a></section>'
        )
    (output / "index.html").write_text(
        (
            '<!doctype html><meta charset="utf-8"><meta '
            'name="viewport" content="width=device-width,'
            'initial-scale=1"><title>视频证据审查</title><style>'
            "body{font:16px/1.7 system-ui;max-width:1400px;"
            "margin:32px auto;padding:20px;color:#163044;"
            "background:#f6f8fa}img{max-width:100%}section{margin:2"
            "8px 0;background:white;padding:20px;border:1px solid "
            "#dce4eb;border-radius:10px}a{color:#08759b}li{margin:8"
            "px 0}</style><h1>视频输入检查</h1><p>"
            "原始时间戳抽帧，输入哈希已复核；本页不代表已完成配准或场景融合。</p><p><a "
            'href="inventory.json">inventory.json</a></p>'
        )
        + summary
        + "".join(sections)
    )


PREFIX = "com.apple.quicktime."


ALLOWED = {
    PREFIX + k
    for k in [
        "make",
        "model",
        "camera.focal_length.35mm_equivalent",
        "camera.lens_model",
        "camera.lens_irisfnumber",
        "camera.frame_readout_time",
    ]
}


CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"udta"}


FOCAL_SPEC = "https://developer.apple.com/documentation/avfoundation/avmetadataidentifier/quicktimemetadatacamerafocallength35mmequivalent"


def atoms(stream, start, end):
    """Iterate over the supported media container atoms."""
    pos = start
    while pos < end:
        if end - pos < 8:
            raise ValueError("Truncated QuickTime atom header")
        stream.seek(pos)
        size, kind = struct.unpack(">I4s", stream.read(8))
        header = 8
        if size == 1:
            if end - pos < 16:
                raise ValueError("Truncated extended atom")
            size = struct.unpack(">Q", stream.read(8))[0]
            header = 16
        elif size == 0:
            size = end - pos
        if size < header or pos + size > end:
            raise ValueError("Invalid QuickTime atom size")
        yield kind, pos + header, pos + size
        pos += size


def metadata_box(stream, start, end, path):
    """Read the requested metadata box."""
    stream.seek(start)
    first = stream.read(4)
    # ISO meta is a FullBox; legacy QuickTime meta starts directly with hdlr.
    offset = 4 if first == b"\0\0\0\0" else 0
    children = list(atoms(stream, start + offset, end))
    keys = {}
    items = []
    for kind, a, b in children:
        if kind != b"keys":
            continue
        stream.seek(a)
        header = stream.read(8)
        if len(header) != 8 or b - a < 8:
            raise ValueError("Truncated metadata keys")
        count = struct.unpack(">I", header[4:])[0]
        pos = a + 8
        if count > (b - pos) // 8:
            raise ValueError("Invalid metadata key count")
        for i in range(1, count + 1):
            stream.seek(pos)
            size, namespace = struct.unpack(">I4s", stream.read(8))
            if size < 8 or pos + size > b:
                raise ValueError("Invalid metadata key size")
            key = stream.read(size - 8).decode("utf-8", "replace")
            if namespace == b"mdta" and key in ALLOWED:
                keys[i] = key
            pos += size
    for kind, a, b in children:
        if kind != b"ilst":
            continue
        for index, c, d in atoms(stream, a, b):
            number = struct.unpack(">I", index)[0]
            if number not in keys:
                continue
            for dtype, e, f in atoms(stream, c, d):
                if dtype != b"data":
                    continue
                stream.seek(e)
                header = stream.read(8)
                if len(header) != 8 or f - e < 8:
                    raise ValueError("Truncated metadata data item")
                datatype = struct.unpack(">I", header[:4])[0] & 0xFFFFFF
                if datatype != 1:
                    continue  # Do not guess unknown binary encodings.
                if f - e > 65536:
                    raise ValueError("Unreasonably large camera metadata text")
                value = stream.read(f - e - 8).decode("utf-8").rstrip("\0")
                items.append(dict(key=keys[number], value=value, container=path, data_type="UTF8"))
    return items


def read_camera_metadata(path):
    """Extract allowlisted static camera metadata."""
    rows = []
    with Path(path).open("rb") as stream:

        def walk(start, end, prefix, depth=0):
            if depth > 12:
                raise ValueError("Unexpectedly deep QuickTime container")
            counts = {}
            for kind, a, b in atoms(stream, start, end):
                index = counts.get(kind, 0)
                counts[kind] = index + 1
                label = prefix + "/" + kind.decode("ascii", "replace") + f"[{index}]"
                if kind == b"meta":
                    rows.extend(metadata_box(stream, a, b, label))
                elif kind in CONTAINERS:
                    walk(a, b, label, depth + 1)

        walk(0, Path(path).stat().st_size, "")
    return rows


def declared_device_check(metadata, declaration):
    """Check declarations; capture modes and stabilization settings do not establish calibration."""
    expected = declaration.get("device_model")
    if not expected:
        return dict(status="not_declared", metadata_models=[])
    models = sorted({row["value"] for row in metadata if row["key"] == PREFIX + "model"})
    if not models:
        return dict(status="metadata_unavailable", metadata_models=[])

    def normalize(value):
        return "".join(str(value).casefold().split())

    matches = all(normalize(value) == normalize(expected) for value in models)
    return dict(status="consistent" if matches else "conflict", metadata_models=models)


def audit(request, output):
    """Compare video camera metadata with the capture declaration."""
    cfg = read_json(request)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    declaration = cfg.get("camera_audit", {}).get("capture_declaration")
    for v in cfg["videos"]:
        row = dict(
            episode=v["id"],
            source_video=str(Path(v["path"]).resolve()),
            source_sha256=sha256(v["path"]),
            metadata=read_camera_metadata(v["path"]),
        )
        if declaration is not None:
            row["declared_device_check"] = declared_device_check(row["metadata"], declaration)
        rows.append(row)
        print(v["id"], row["metadata"], flush=True)
    write_json(
        output / "review.json",
        dict(
            schema="ego_sim.video_camera_metadata.v1",
            rows=rows,
            audit_only=True,
            poses_fitted=False,
            automatic_gates_passed=False,
            visual_review_required=False,
            pixel_intrinsics_calibrated=False,
            metadata_specification=FOCAL_SPEC,
            capture_declaration=declaration,
            metric_scale_measured=False,
            limitations=[
                "Equivalent focal length alone does not establish the active sensor crop or stabilization transform.",
                (
                    "This reader reports allowlisted static UTF-8 camera "
                    "metadata; it does not decode proprietary timed sensor "
                    "records."
                ),
                (
                    "Capture declarations are user statements; matching a "
                    "device model does not independently verify zoom, "
                    "stabilization, crop or metric dimensions."
                ),
                "No camera, hand, object pose, scale or intrinsic matrix was fitted or modified.",
            ],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("videos", type=Path)
    p.add_argument("output", type=Path, nargs="?")
    p.add_argument(
        "--check-capture", action="store_true", help="Check request hashes and declarations without decoding media"
    )
    p.add_argument("--known-manifest", type=Path)
    p.add_argument("--samples", type=int, default=12)
    p.add_argument("--max-size", type=int, default=768)
    p.add_argument(
        "--refresh-page",
        action="store_true",
        help="Render existing inventory and optional evidence-review.json without resampling",
    )
    a = p.parse_args()
    if a.check_capture:
        import json

        from ego_sim.workflow.intake import check

        if a.output or a.refresh_page or a.known_manifest:
            p.error("Use --check-capture with a single request path")
        result = check(read_json(a.videos), a.videos.resolve().parent)
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result["complete"] else 1)
    if not a.output:
        p.error("Provide the inventory output directory")
    if a.refresh_page:
        if Path(read_json(a.output / "inventory.json")["source"]).resolve() != a.videos.resolve():
            raise ValueError("Input folder does not match existing inventory")
        render_index(a.output)
    else:
        inventory(a.videos, a.output, a.known_manifest, a.samples, a.max_size)
