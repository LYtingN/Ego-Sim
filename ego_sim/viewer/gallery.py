"""Render reference galleries in isolated folders using forward kinematics."""

import argparse
import json
import os
import shlex
import signal
from dataclasses import replace
from pathlib import Path

import numpy as np

from ego_sim import ROOT
from ego_sim.io import read_json, sha256, write_json
from ego_sim.motion.reference import ReferenceState


def resolve_source(request, cfg=None):
    """Resolve a gallery source and verify its upstream evidence."""
    cfg = read_json(request) if cfg is None else cfg
    if cfg.get("workflow_run"):
        from ego_sim.scene_workflow import current_step, inspect

        run = (request.resolve().parent / cfg["workflow_run"]).resolve()
        report = inspect(run)
        state = read_json(run / "workflow.json")
        required = ["surface_contact.prepare", "surface_contact.fit", "surface_contact.review"]
        states = {row["operation"]: row["status"] for row in report["steps"]}
        if any(states.get(name) != "complete" for name in required):
            raise ValueError("Demo requires a complete, hash-verified surface-contact run")
        fitted = run / current_step(state, "surface_contact.fit")["output"]
        source = Path(read_json(fitted / "fit.json")["scene"])
        review_path = run / current_step(state, "surface_contact.review")["output"] / "review.json"
    else:
        source = (request.resolve().parent / cfg["scene"]).resolve()
        review_path = (request.resolve().parent / cfg["review"]).resolve() if cfg.get("review") else None
    return source, review_path


def prepare(request, output):
    """Prepare isolated playback folders for selected episodes."""
    from ego_sim.io import clone_episode

    cfg = read_json(request)
    if cfg["schema"] != "ego_sim.reference_gallery.v1":
        raise ValueError("Invalid reference gallery request")
    if cfg.get("bundle"):
        from ego_sim.viewer.bundle import export

        return export(request.resolve().parent / cfg["bundle"], output)
    source, review_path = resolve_source(request, cfg)
    proof = read_json(review_path) if review_path else {}
    reviews = {r["id"]: r for r in proof.get("episodes", [])}
    background_asset = None
    background_evidence = []
    if cfg.get("background_run"):
        from ego_sim.scene_workflow import verify_revision, verify_sources

        background_run = (request.resolve().parent / cfg["background_run"]).resolve()
        state = read_json(background_run / "workflow.json")
        verify_sources(background_run, state)
        if state.get("pipeline", "background") != "background" or state["current"] is None:
            raise ValueError("Preview background requires an accepted background revision")
        revision = state["revisions"][state["current"]]
        verify_revision(revision)
        background = Path(revision["scene"])
        parameters = read_json(background / "parameters.json")
        original = read_json(source / "parameters.json")
        if (
            parameters.get("background", {}).get("photo_reference")
            != original.get("background", {}).get("photo_reference")
            or "world_from_photo" not in parameters
            or "world_from_photo" not in original
            or not np.allclose(parameters["world_from_photo"], original["world_from_photo"], atol=1e-10, rtol=0)
        ):
            raise ValueError("Background and motion must share the same photo reference and world frame")
        assets = set()
        for entry in parameters["episodes"]:
            folder = background / entry["id"] / "mjlab"
            assets.add((folder / read_json(folder / "scene.json")["background_asset_npz"]).resolve())
        if len(assets) != 1:
            raise ValueError("Preview requires one shared background asset")
        background_asset = assets.pop()
        background_evidence = [
            background_asset,
            background / "parameters.json",
            Path(revision["review_folder"]) / "review.json",
        ]
    inventory = read_json(source / "parameters.json")["episodes"]
    known = {e["id"] for e in inventory}
    selected = cfg.get("episodes", [e["id"] for e in inventory])
    if len(set(selected)) != len(selected) or not set(selected) <= known:
        raise ValueError("Unknown or duplicate episode")
    comparisons = {}
    for identity in selected if review_path else []:
        src = source / identity / "mjlab"
        row = reviews[identity]
        full_hand = proof.get("schema") == "ego_sim.full_hand_review.v1"
        trajectory, key, filename = (
            ("full-hand.npz", "sha256", "native-comparison.jpg")
            if full_hand
            else ("hand-object-trajectory.npz", "trajectory_sha256", "comparison.jpg")
        )
        if full_hand and (src / "hand-object-trajectory.npz").exists():
            raise ValueError("A full-hand review cannot certify a later contact reference")
        if row.get(key) != sha256(src / trajectory):
            raise ValueError("Review belongs to a different trajectory: " + identity)
        comparison = review_path.parent / identity / filename
        if row.get("comparison_sha256") != sha256(comparison):
            raise ValueError("Native comparison changed or has no hash; regenerate the review: " + identity)
        comparisons[identity] = comparison
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for identity in selected:
        src = source / identity / "mjlab"
        dst = output / "episodes" / identity / "mjlab"
        reference = ReferenceState(src)
        model = clone_episode(
            src,
            dst,
            references=("task-trajectory.npz", "hand-object-trajectory.npz", "source-reference.npz", "full-hand.npz"),
        )
        if background_asset is not None:
            model["background_asset_npz"] = str(background_asset)
            model.setdefault("provenance", {})["preview_background"] = dict(
                workflow=str(background_run),
                revision=revision["id"],
                scope="accepted visual background coverage; source motion and collision geometry preserved",
            )
        model.setdefault("replay", {}).update(trajectory_only=True, comparison_panels=False)
        corrected = reference.surface is not None
        kind = (
            "surface_contact"
            if corrected
            else "task"
            if (src / "task-trajectory.npz").exists()
            else "rigid"
            if model.get("object_motion") == "video_silhouette_estimate"
            else "assembly"
            if model.get("provenance", {}).get("assembly")
            else "full_hand"
            if (src / "full-hand.npz").exists()
            else "three_point"
            if model.get("three_point_tracking")
            else "static"
        )
        label = {
            "assembly": "任务场景候选 · 含几何／物体运动先验",
            "rigid": "视频拟合物体轨迹 · 几何含补全先验",
            "surface_contact": "完整手接触候选 · 未验收",
            "task": "任务轨迹参考",
            "full_hand": "完整人手估计 · 未验收",
            "three_point": "头／双腕估计 · 未验收",
            "static": "静态场景检查 · 未验收",
        }[kind]
        model["replay"]["notice"] = label + "；reference 回放，不执行动力学。"
        write_json(dst / "scene.json", model)
        tracked = (
            [src / "scene.json", src / "episode.npz"]
            + [
                src / n
                for n in ["task-trajectory.npz", "hand-object-trajectory.npz", "full-hand.npz", "source-reference.npz"]
                if (src / n).exists()
            ]
            + background_evidence
        )
        from ego_sim.viewer.bundle import asset_fields

        tracked.extend((dst / asset[field]).resolve() for asset, field in asset_fields(model))
        evidence = {}
        if review_path:
            import shutil

            row = reviews[identity]
            comparison = comparisons[identity]
            (output / "comparisons").mkdir(exist_ok=True)
            shutil.copy2(comparison, output / "comparisons" / f"{identity}.jpg")
            tracked.extend([review_path, comparison])
            evidence = dict(
                review=row,
                review_scope=proof.get("schema", proof.get("scope")),
                comparison=f"comparisons/{identity}.jpg",
            )
        rows.append(
            dict(
                id=identity,
                label=label,
                reference_kind=kind,
                reference_selection=reference.describe(),
                full_hand_corrected=corrected,
                scene=str(dst.resolve()),
                sources_sha256={str(p.resolve()): sha256(p) for p in tracked},
                **evidence,
            )
        )
    write_json(
        output / "gallery.json",
        dict(
            schema=cfg["schema"],
            episodes=rows,
            request_sha256=sha256(request),
            render=cfg.get("render", {}),
            default_episode=cfg.get("default_episode", selected[0]),
            interpretation="Reference playback only; full hand refinement exists only where explicitly labelled.",
        ),
    )
    write_page(output)
    launcher = ROOT / "scripts/view_mesh_scene.sh"
    (output / "launch.sh").write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\nexec bash "
        + shlex.quote(str(launcher))
        + " "
        + shlex.quote(str(output.resolve()))
        + ' "${2:-8788}" "${1:-}"\n'
    )


def verify(row, base=None):
    """Check that the gallery matches its source scene."""
    for name, digest in row["sources_sha256"].items():
        if sha256((base or Path.cwd()) / name) != digest:
            raise ValueError("Reference source changed: " + name)


def render_episode(row, settings, output):
    """Render source, ego and orbit views for one episode."""
    import imageio_ffmpeg
    from mjlab.viewer.offscreen_renderer import OffscreenRenderer
    from PIL import Image, ImageDraw

    from ego_sim.viewer.rendering import update_camera, update_hand_meshes
    from ego_sim.viewer.scene import PARK, pose_vector
    from ego_sim.viewer.simulation import RigidEpisode

    verify(row, output)
    folder = output / row["scene"]
    dest = output / "movies"
    dest.mkdir(exist_ok=True)
    movie = dest / (row["id"] + ".mp4")
    meta = movie.with_suffix(".json")
    if meta.exists():
        old = read_json(meta)
        if (
            old["sources_sha256"] == row["sources_sha256"]
            and old["settings"] == settings
            and sha256(movie) == old["movie_sha256"]
        ):
            print("Cached " + row["id"], flush=True)
            return
        raise ValueError("Preview differs; use a fresh output directory")
    demo = RigidEpisode(folder)
    renderer = None
    writer = None
    try:
        d = demo.episode
        sampler = ReferenceState(folder, d)
        width = int(settings.get("width", 384)) // 2 * 2
        from ego_sim.viewer.splats import SceneAppearance

        appearance = SceneAppearance(demo.cfg, folder)
        height = round(width * d["image_size"][1] / d["image_size"][0] / 2) * 2
        fps = float(settings.get("fps", 6))
        if width < 64 or fps <= 0:
            raise ValueError("Positive render dimensions and fps required")
        if "hand_vertices" in d:
            for g in range(demo.sim.mj_model.ngeom):
                if (demo.sim.mj_model.body(int(demo.sim.mj_model.geom_bodyid[g])).name or "").startswith(
                    ("left_", "right_")
                ):
                    demo.sim.mj_model.geom_group[g] = 4
        orbit = settings.get("orbit", {})
        if set(orbit) - {"lookat", "distance", "elevation", "azimuth"}:
            raise ValueError("Orbit settings are lookat, distance, elevation and azimuth")
        orbit_pose = (
            np.asarray(settings["orbit_camera_to_world"], float) if "orbit_camera_to_world" in settings else None
        )
        if orbit_pose is not None and (
            orbit_pose.shape != (4, 4)
            or not np.isfinite(orbit_pose).all()
            or not np.allclose(orbit_pose[3], [0, 0, 0, 1])
            or not np.allclose(orbit_pose[:3, :3].T @ orbit_pose[:3, :3], np.eye(3), atol=1e-6)
            or np.linalg.det(orbit_pose[:3, :3]) < 0
        ):
            raise ValueError("Orbit camera requires a rigid OpenCV camera-to-world pose")
        cfg = replace(
            demo.env.cfg.viewer,
            width=width,
            height=height,
            geom_group=(1, 1, int(demo.cfg.get("render_background_mesh", True)), 1, 0, 1),
            site_group=(0,) * 6,
            enable_shadows=False,
            **orbit,
        )
        renderer = OffscreenRenderer(demo.sim.mj_model, cfg, demo.scene)
        renderer._model.vis.quality.offsamples = 0
        renderer.initialize()
        writer = imageio_ffmpeg.write_frames(
            str(movie),
            (width * 3, height + 44),
            fps=fps,
            codec="libx264",
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            macro_block_size=2,
            output_params=["-crf", "23", "-movflags", "+faststart"],
        )
        writer.send(None)
        times = np.linspace(d["t"][0], d["t"][-1], int(np.ceil((d["t"][-1] - d["t"][0]) * fps)) + 1)
        rows = []
        poster_index = len(times) // 2
        grasp_history = []
        object_history = []
        for n, stamp in enumerate(times):
            i, pose, visual = sampler.sample(stamp)
            demo.set_tracking(i, reference=True, time=stamp)
            demo.set_camera(d["camera"][i])
            valid = np.isfinite(pose).all()
            demo.set_object(pose_vector(pose) if valid else [*PARK, 1, 0, 0, 0])
            demo.sim.forward()
            renderer._opt.geomgroup[1] = valid
            update_hand_meshes(renderer, visual, 0)
            update_camera(renderer, d, i)
            renderer.update(demo.sim.data, camera="head/ego")
            ego = appearance.render(renderer)
            renderer.update(demo.sim.data)
            if settings.get("trails", False):
                from ego_sim.viewer.rendering import add_trail

                side = sampler.side if sampler.surface else 0
                grasp_history.append(visual["hands"][0, side, [4, 8]].mean(0))
                object_history.append(pose[:3, 3])
                add_trail(renderer._renderer.scene, grasp_history, [1.0, 0.9, 0.1, 1.0])
                add_trail(renderer._renderer.scene, object_history, [1.0, 0.4, 0.1, 1.0])
            if orbit_pose is not None:
                # A scanned world's up axis need not be +Z. Preserve its frame;
                # an explicit inspection camera also controls roll.
                for camera in renderer._renderer.scene.camera:
                    camera.pos = orbit_pose[:3, 3]
                    camera.forward = orbit_pose[:3, 2]
                    camera.up = -orbit_pose[:3, 1]
            orbit = appearance.render(renderer)
            index = int(d.get("source_capture_index", np.arange(len(d["t"])))[i])
            source_time = float(d.get("source_capture_t", d["t"])[i])
            rgb_path = folder.parent / "capture/images" / f"{index:06d}.jpg"
            canvas = Image.new("RGB", (width * 3, height + 44), "#17212c")
            if rgb_path.exists():
                import cv2

                from ego_sim.perception.texture import source_camera_transform

                with Image.open(rgb_path) as rgb:
                    # A legacy bundle may predate the explicit source preprocessing field.
                    preprocessing = demo.cfg.get("replay", {}).get("source_preprocessing")
                    transform = source_camera_transform(
                        rgb.size, d["image_size"], preprocessing or settings.get("source_preprocessing")
                    )
                    pixels = cv2.warpPerspective(
                        np.asarray(rgb.convert("RGB")), transform, tuple(map(int, d["image_size"]))
                    )
                    canvas.paste(Image.fromarray(pixels).resize((width, height)), (0, 0))
            else:
                ImageDraw.Draw(canvas).text((8, 20), "RGB observation missing", fill="white")
            canvas.paste(Image.fromarray(ego), (width, 0))
            canvas.paste(Image.fromarray(orbit), (width * 2, 0))
            kind = {
                "assembly": "TASK SCENE: GEOMETRY / OBJECT MOTION PRIORS; REFERENCE ONLY",
                "rigid": "VIDEO-FITTED OBJECT MOTION; GEOMETRY PRIORS; REFERENCE ONLY",
                "surface_contact": "FULL HAND CONTACT CANDIDATE (UNACCEPTED)",
                "full_hand": "ESTIMATED HUMAN HANDS (UNACCEPTED)",
                "three_point": "HEAD / WRIST ESTIMATES (UNACCEPTED)",
                "static": "STATIC SCENE CHECK (UNACCEPTED)",
                "task": "TASK REFERENCE",
            }.get(
                row.get("reference_kind"),
                "FULL HAND CANDIDATE (UNACCEPTED)" if row["full_hand_corrected"] else "TASK PATH + RAW HAND",
            )
            draw = ImageDraw.Draw(canvas)
            draw.text(
                (6, height + 4),
                f"{row['id']} | {kind} | source t={stamp:.2f}s | RGB sample={source_time:.2f}s",
                fill="white",
            )
            backend = "3DGS + mjlab" if appearance.gaussians else "mjlab reference"
            for x, title in [
                (0, "RGB (nearest observation)"),
                (width, backend + " / ego"),
                (width * 2, backend + " / orbit"),
            ]:
                draw.text((x + 6, height + 23), title, fill="white")
            writer.send(np.asarray(canvas))
            if n == poster_index:
                canvas.save(movie.with_suffix(".jpg"), quality=91)
            rows.append(
                dict(
                    source_time_s=float(stamp),
                    source_frame=i,
                    rgb_index=index,
                    rgb_time_s=source_time,
                    object_visible=bool(valid),
                )
            )
            if n % 60 == 0:
                print(f"{row['id']}: {n}/{len(times)}", flush=True)
    finally:
        if writer is not None:
            writer.close()
        if renderer is not None:
            renderer.close()
        demo.env.close()
    verify(row, output)
    write_json(
        meta,
        dict(
            id=row["id"],
            settings=settings,
            sources_sha256=row["sources_sha256"],
            movie_sha256=sha256(movie),
            frames=rows,
            full_clip=True,
            source_time_playback=True,
            dynamics_steps=0,
            reference_only=True,
        ),
    )
    print("Rendered " + str(movie), flush=True)


def write_page(output):
    """Write the local HTML gallery."""
    cfg = read_json(output / "gallery.json")
    rows = []
    for row in cfg["episodes"]:
        if (output / "movies" / f"{row['id']}.json").exists():
            review = row.get("review", {})
            m = review.get("metrics", {})
            details = ""
            if review:
                if row.get("review_scope") == "ego_sim.full_hand_review.v1":
                    details = "人手姿态一致性检查；未执行手物接触修复"
                else:
                    iou = m.get("heldout_object_iou_median")
                    details = (
                        f"接触间隙 P90 {m['contact_gap_p90_m'] * 1000:.2f} "
                        f"mm · 最大穿透 {m['max_skin_penetration_m'] * 1000:.2f} "
                        "mm · 物体图像 IoU "
                    ) + (f"{iou:.3f}" if iou is not None else "无留出证据")
                details += " · " + (
                    "自动检查通过，仍须视觉验收" if review["automatic_checks_passed"] else "仍有验收项未通过"
                )
            rows.append(dict(id=row["id"], label=row["label"], details=details, comparison=row.get("comparison")))
    payload = json.dumps(rows, ensure_ascii=False).replace("<", "\\u003c")
    page = (
        '<!doctype html><html lang="zh"><meta charset="utf-8"><meta '
        'name="viewport" content="width=device-width,initial-scale=1">\n'
        "<title>mjlab · 逐段 Reference</title><style>body{background:#111a24;"
        "color:#e7edf3;font:16px system-ui;margin:24px auto;"
        "max-width:1200px;padding:0 16px}video{width:100%;"
        "background:#000}button,select{font:inherit;padding:8px;margin:5px;"
        "background:#26394c;color:white;border:1px solid "
        "#567}p{color:#b4c4d3}.links a{color:#8fc8ff;margin:10px;"
        "display:inline-block}</style>\n"
        "<h2>mjlab · 逐段 Reference</h2><p>左：原视频最近观测帧\u3000中：mjlab 第一视角\u3000右：mjlab "
        "场景视角。均为参考回放，不是动力学执行。</p>\n"
        '<button id="prev">上一段</button><select id="episode"></select>'
        '<button id="next">下一段</button>\n'
        '<select id="speed"><option value="0.25">0.25 倍</option><option '
        'value="0.5">0.5 倍</option><option value="1" selected>1 倍</option>'
        "</select>\n"
        '<p id="label"></p><p id="metrics"></p><a id="comparison" '
        'style="color:#8fc8ff" target="_blank">查看原生验收对照</a><video '
        'id="movie" controls preload="metadata"></video><div class="links" '
        'id="links"></div>\n'
        "<p>各片段的重建阶段和验收状态见标签。视频按源时间播放；缺失观测保留，"
        "不代表连续跟踪成功。交互 3D 回放使用本目录 "
        "launch.sh。</p>\n"
        "<script>const rows=PAYLOAD;const "
        "select=document.getElementById('episode'),"
        "movie=document.getElementById('movie');\n"
        "rows.forEach((r,i)=>{const o=document.createElement('option');"
        "o.value=i;o.textContent=r.id+' · '+r.label;select.append(o);const "
        "a=document.createElement('a');a.href='movies/'+r.id+'.mp4';"
        "a.textContent=r.id;document.getElementById('links').append(a)});\n"
        "function show(i){if(!rows.length)return;i=Math.max(0,"
        "Math.min(rows.length-1,i));select.value=i;let r=rows[i];"
        "movie.src='movies/'+r.id+'.mp4';"
        "movie.poster='movies/'+r.id+'.jpg';"
        "document.getElementById('label').textContent=r.label;"
        "document.getElementById('metrics').textContent=r.details;let "
        "c=document.getElementById('comparison');c.hidden=!r.comparison;"
        "c.href=r.comparison||'#';movie.load()}\n"
        "select.onchange=()=>show(+select.value);"
        "document.getElementById('prev').onclick=()=>show(+select.value-1);"
        "document.getElementById('next').onclick=()=>show(+select.value+1);"
        "\n"
        "document.getElementById('speed').onchange=e=>"
        "movie.playbackRate=+e.target.value;movie.onloadedmetadata=()=>"
        "movie.playbackRate=+document.getElementById('speed').value;\n"
        "show(Math.max(0,rows.findIndex(r=>r.id===DEFAULT)));</script>"
        "</html>"
    )
    page = page.replace("PAYLOAD", payload).replace("DEFAULT", json.dumps(cfg["default_episode"]))
    temporary = output / f".index-{os.getpid()}.tmp"
    temporary.write_text(page)
    temporary.replace(output / "index.html")


def status(output):
    """Verify the deliverable separately from scene reconstruction acceptance."""
    cfg = read_json(output / "gallery.json")
    rows = []
    for row in cfg["episodes"]:
        verify(row, output)
        movie = output / "movies" / f"{row['id']}.mp4"
        meta = movie.with_suffix(".json")
        ready = False
        if movie.exists() and meta.exists():
            report = read_json(meta)
            ready = (
                report["movie_sha256"] == sha256(movie)
                and report["sources_sha256"] == row["sources_sha256"]
                and report["settings"] == cfg["render"]
                and report.get("full_clip", False)
            )
        if row.get("comparison") and sha256(output / row["comparison"]) != row["review"]["comparison_sha256"]:
            raise ValueError("Copied native comparison changed: " + row["id"])
        rows.append(
            dict(
                id=row["id"],
                movie_verified=ready,
                full_hand_corrected=row["full_hand_corrected"],
                automatic_checks_passed=row.get("review", {}).get("automatic_checks_passed"),
            )
        )
    return dict(
        episodes=rows,
        complete=bool(rows) and all(r["movie_verified"] for r in rows),
        reference_only=True,
        reconstruction_accepted=False,
    )


def add_navigation(viewer, rows, index):
    """Attach navigation controls to the viewer."""
    options = tuple(r["id"] + " · " + r["label"] for r in rows)
    selected = viewer.server.gui.add_dropdown("视频片段", options=options, initial_value=options[index])
    buttons = viewer.server.gui.add_button_group("逐段查看", options=("上一段", "下一段"))
    viewer.next_episode = None

    def choose(target):
        target = max(0, min(len(rows) - 1, target))
        if target != index:
            with viewer.lock:
                viewer.next_episode = target
                viewer.stopped = True

    @selected.on_update
    def changed(event):
        if event.client is not None:
            choose(options.index(selected.value))

    @buttons.on_click
    def step(event):
        choose(index + (-1 if event.target.value == "上一段" else 1))


def serve(output, episode=None, port=8788):
    """Serve the local gallery for interactive inspection."""
    from ego_sim.viewer.replay import ReplayViewer

    cfg = read_json(output / "gallery.json")
    rows = cfg["episodes"]
    ids = [r["id"] for r in rows]
    target = episode or cfg["default_episode"]
    if target not in ids:
        matches = [i for i in ids if i.rsplit("-", 1)[-1] == target.zfill(2)]
        if len(matches) != 1:
            raise ValueError("Unknown episode: " + target)
        target = matches[0]
    index = ids.index(target)
    first = True
    while True:
        verify(rows[index], output)
        viewer = ReplayViewer(output / rows[index]["scene"], port)
        port = viewer.server.get_port()
        viewer.play.value = False
        add_navigation(viewer, rows, index)
        for signum in (signal.SIGINT, signal.SIGTERM):
            signal.signal(signum, lambda *_, viewer=viewer: setattr(viewer, "stopped", True))
        viewer.serve(open_browser=first)
        first = False
        if viewer.next_episode is None:
            break
        index = viewer.next_episode


def main():
    """Dispatch gallery preparation, rendering or inspection."""
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    q = sub.add_parser("prepare")
    q.add_argument("request", type=Path)
    q.add_argument("output", type=Path)
    q = sub.add_parser("render")
    q.add_argument("output", type=Path)
    q.add_argument("--episodes", nargs="+")
    q.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    q = sub.add_parser("status")
    q.add_argument("output", type=Path)
    q = sub.add_parser("serve")
    q.add_argument("output", type=Path)
    q.add_argument("--episode")
    q.add_argument("--port", type=int, default=8788)
    a = p.parse_args()
    if a.action == "prepare":
        prepare(a.request, a.output)
    elif a.action == "status":
        print(json.dumps(status(a.output), ensure_ascii=False, indent=2))
    elif a.action == "serve":
        serve(a.output, a.episode, a.port)
    else:
        cfg = read_json(a.output / "gallery.json")
        rows = [row for row in cfg["episodes"] if not a.episodes or row["id"] in a.episodes]
        if a.workers == 1:
            for row in rows:
                render_episode(row, cfg["render"], a.output)
                write_page(a.output)
        else:
            import subprocess
            import sys
            from concurrent.futures import ThreadPoolExecutor

            (a.output / "logs").mkdir(exist_ok=True)

            def launch(row):
                with (a.output / "logs" / f"{row['id']}.log").open("w") as log:
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "ego_sim.viewer.gallery",
                            "render",
                            str(a.output),
                            "--episodes",
                            row["id"],
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
                print("Rendered " + row["id"], flush=True)

            with ThreadPoolExecutor(max_workers=a.workers) as executor:
                list(executor.map(launch, rows))
            write_page(a.output)


if __name__ == "__main__":
    main()
