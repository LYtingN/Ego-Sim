"""Source-timestamped event evidence and conservative contact interval contracts."""

import argparse
from html import escape
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ego_sim.io import read_json, read_npz, sha256
from ego_sim.io import write_json_atomic as write_json


def source_evidence(path, videos):
    """Verify the original video and image hashes for event annotations."""
    path = Path(path)
    known = {v["id"]: v for v in videos}
    paths = {path}
    for episode in read_json(path)["episodes"]:
        if episode["id"] not in known:
            continue
        video = known[episode["id"]]
        if episode.get("source_sequence") and episode["source_sequence"] != video.get("source_sequence"):
            raise ValueError("Event annotations belong to another source sequence")
        if episode.get("source_video_sha256") and episode["source_video_sha256"] != sha256(video["path"]):
            raise ValueError("Event annotations belong to another source video")
        frames = list(episode.get("evidence", []))
        for event in episode["events"].values():
            frames.extend((event or {}).get("evidence", []))
        for frame in frames:
            source = (path.resolve().parent / frame["source"]).resolve()
            if sha256(source) != frame["sha256"]:
                raise ValueError("Source event evidence changed")
            paths.add(source)
    return paths


def source_files(cfg):
    """Collect the source geometry used to display event boundaries."""
    paths = set()
    for video in cfg["videos"]:
        paths.update((Path(video["hand_geometry"]) / "frames").glob("*.npz"))
        paths.add(Path(video["hand_geometry"]) / "inference.json")
    return paths


def prepare(request, output):
    """Prepare timestamped frames for human contact annotation."""
    cfg = read_json(request)
    output.mkdir(parents=True, exist_ok=False)
    stride = int(cfg.get("events", {}).get("sheet_stride", 2))
    if stride < 1:
        raise ValueError("Positive sheet stride required")
    episodes = []
    sections = []
    for video in cfg["videos"]:
        root = Path(video["hand_geometry"])
        info = read_json(root / "inference.json")
        if info["source_sha256"] != sha256(video["path"]):
            raise ValueError("Geometry cache belongs to another source video")
        rows = []
        tiles = []
        files = sorted((root / "frames").glob("*.npz"))
        for i, p in enumerate(files):
            d = read_npz(p)
            row = dict(index=i, time_s=float(d["t"]), source=str(p.resolve()), sha256=sha256(p))
            rows.append(row)
            if i % stride == 0 or i == len(files) - 1:
                tile = Image.new("RGB", (384, 250), "#19232b")
                tile.paste(Image.fromarray(d["rgb"]).resize((384, 224)))
                ImageDraw.Draw(tile).text((5, 228), f"{video['id']} index={i} t={row['time_s']:.3f}s", fill="white")
                tiles.append(tile)
        sheet = Image.new("RGB", (384 * 6, 250 * ((len(tiles) + 5) // 6)), "#19232b")
        for i, tile in enumerate(tiles):
            sheet.paste(tile, ((i % 6) * 384, (i // 6) * 250))
        name = video["id"] + ".jpg"
        sheet.save(output / name, quality=94)
        episodes.append(dict(id=video["id"], rows=rows, sheet=name, sheet_sha256=sha256(output / name)))
        sections.append(f'<h2>{escape(video["id"])}</h2><img width="100%" src="{escape(name)}">')
    write_json(output / "observations.json", dict(schema="ego_sim.event_observations.v1", episodes=episodes))
    write_json(
        output / "review.json",
        dict(
            automatic_gates_passed=False,
            audit_only=True,
            scope="source event inspection; no event labels inferred automatically",
            episodes=len(episodes),
            issues=[],
        ),
    )
    (output / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Source event evidence</title>' + "".join(sections)
    )


EVENTS = ("first_contact", "lift_off", "set_down", "release")


def compile_events(annotations, observations, output):
    """Brackets refer to original observed frames; never invent an exact onset."""
    labels = read_json(annotations)
    source = read_json(observations / "observations.json")
    if labels["observations_sha256"] != sha256(observations / "observations.json"):
        raise ValueError("Event annotations refer to different observations")
    sources = {v["id"]: v for v in source["episodes"]}
    episodes = []
    if {e["id"] for e in labels["episodes"]} != set(sources) or len(labels["episodes"]) != len(sources):
        raise ValueError("Annotate every episode exactly once")
    for ep in labels["episodes"]:
        src = sources[ep["id"]]
        if ep.get("sheet_sha256") != src["sheet_sha256"] or sha256(observations / src["sheet"]) != src["sheet_sha256"]:
            raise ValueError("Event review must bind the source contact sheet")
        if ep["acting_hand"] not in ("left", "right", "both", "unknown"):
            raise ValueError("Explicit source-reviewed hand required")
        if not ep.get("reviewer") or not ep.get("observations"):
            raise ValueError("Event review requires reviewer and observations")
        events = {}
        previous = -np.inf
        for name in EVENTS:
            entry = ep["events"][name]
            if entry is None:
                events[name] = dict(status="unobserved", time_interval_s=None)
                continue
            a, b = entry["source_indices"]
            if entry.get("confidence") not in ("low", "medium", "high") or not entry.get("observation"):
                raise ValueError("Event confidence and visual observation required")
            if not 0 <= a <= b < len(src["rows"]):
                raise ValueError("Invalid source bracket")
            lo, hi = [src["rows"][i]["time_s"] for i in (a, b)]
            if lo < previous:
                raise ValueError("Event brackets must follow task order")
            previous = lo
            evidence = []
            for i in (a, b):
                frame = src["rows"][i]
                if sha256(frame["source"]) != frame["sha256"]:
                    raise ValueError("Source evidence changed")
                evidence.append(frame)
            events[name] = dict(
                status="source_visual_bracket",
                time_interval_s=[lo, hi],
                confidence=entry["confidence"],
                evidence=evidence,
                observation=entry["observation"],
            )
        touch, release = [events[n]["time_interval_s"] for n in ("first_contact", "release")]
        end_contact = ep.get("contact_at_clip_end", False)
        if end_contact and (release is not None or not touch):
            raise ValueError("End contact requires observed contact and an unobserved release")
        end = src["rows"][-1]["time_s"] if end_contact else (release[0] if release else None)
        certain = [touch[1], end] if touch and end is not None and touch[1] < end else None
        episodes.append(
            dict(
                ep,
                events=events,
                contact_certain_interval_s=certain,
                source_interval_s=[src["rows"][0]["time_s"], src["rows"][-1]["time_s"]],
                event_times_are_exact=False,
                source_video_sha256=labels.get("video_sha256", {}).get(ep["id"]),
            )
        )
    result = dict(
        schema="ego_sim.interaction_events.v1",
        episodes=episodes,
        annotations_sha256=sha256(annotations),
        observations=str((observations / "observations.json").resolve()),
        observations_sha256=sha256(observations / "observations.json"),
        limitations=[
            "Visual event brackets, not force measurements.",
            "No carrying hand or event inferred from reconstructed wrist-object distance.",
        ],
    )
    write_json(output, result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest="action", required=True)
    for action, names in [
        ("prepare", ["request", "output"]),
        ("compile_events", ["annotations", "observations", "output"]),
    ]:
        q = s.add_parser(action)
        for name in names:
            q.add_argument(name, type=Path)
    args = vars(p.parse_args())
    action = args.pop("action")
    globals()[action](**args)
