"""Calibrated cameras, visual hand meshes and synchronized real/sim panels."""

import base64
import json
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO

import mujoco
import numpy as np
from mjlab.viewer.offscreen_renderer import OffscreenRenderer
from PIL import Image
from scipy.spatial.transform import Rotation


def update_camera(renderer, episode, frame, name="head/ego"):
    """Update the native camera from the calibrated frame."""
    if "intrinsics_per_frame" not in episode:
        return
    from ego_sim.geometry.camera_model import native_intrinsics

    model = renderer._model
    index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, name)
    if index < 0:
        raise ValueError(f"Missing calibrated camera {name}")
    width, height = episode["image_size"]
    scale = model.cam_sensorsize[index] / [width, height]
    model.cam_intrinsic[index] = native_intrinsics(episode["intrinsics_per_frame"][frame], [width, height]) * np.tile(
        scale, 2
    )


def add_trail(scene, points, color):
    """Native inspection overlay; never adds geometry to the physics model."""
    for a, b in zip(points[:-1], points[1:], strict=False):
        if not np.isfinite([a, b]).all() or np.linalg.norm(np.asarray(b) - a) < 1e-7:
            continue
        if scene.ngeom >= scene.maxgeom:
            break
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geom, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.asarray(color, float)
        )
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, 2.0, a, b)
        scene.ngeom += 1


def update_hand_meshes(renderer, episode, frame):
    """Update the displayed hand surfaces for the current frame."""
    from ego_sim.motion.playback import hand_surface

    model = renderer._model
    for side, name in enumerate(("left", "right")):
        mesh_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, f"mano_{name}")
        if mesh_id < 0:
            continue
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"mano_{name}")
        track, faces = hand_surface(episode, side)
        vertices = track[frame]
        valid = np.isfinite(vertices).all()
        model.geom_rgba[geom_id, 3] = float(valid)
        if not valid:
            continue
        rotation = Rotation.from_quat(model.mesh_quat[mesh_id], scalar_first=True).as_matrix()
        local = (vertices - model.mesh_pos[mesh_id]) @ rotation
        start, count = model.mesh_vertadr[mesh_id], model.mesh_vertnum[mesh_id]
        model.mesh_vert[start : start + count] = local
        normals = np.zeros_like(local)
        cross = np.cross(local[faces[:, 1]] - local[faces[:, 0]], local[faces[:, 2]] - local[faces[:, 0]])
        for j in range(3):
            np.add.at(normals, faces[:, j], cross)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
        # MuJoCo may split normals at creases, so use its face-normal mapping.
        face_start = model.mesh_faceadr[mesh_id]
        compiled_faces = model.mesh_face[face_start : face_start + len(faces)]
        normal_ids = model.mesh_facenormal[face_start : face_start + len(faces)]
        normal_start = model.mesh_normaladr[mesh_id]
        model.mesh_normal[normal_start + normal_ids.ravel()] = normals[compiled_faces.ravel()]
        model.geom_rbound[geom_id] = max(2.0, float(np.linalg.norm(local, axis=1).max()))
        mujoco.mjr_uploadMesh(model, renderer.renderer._mjr_context, mesh_id)


PAGE = (
    '<!doctype html><html lang="zh"><meta charset="utf-8">\n'
    '<meta name="viewport" content="width=device-width,'
    'initial-scale=1"><title>Ego Sim · Real / Sim</title>\n'
    "<style>\n"
    "*{box-sizing:border-box}body{margin:0;background:#141414;"
    "color:#eee;font:13px system-ui}\n"
    "iframe{position:fixed;inset:0;width:100%;height:100%;border:0}\n"
    "#compare{position:fixed;top:12px;left:12px;width:min(660px,"
    "calc(100vw - 350px));z-index:3;\n"
    " border:1px solid #53616b;border-radius:8px;background:#20262be8;"
    "overflow:hidden;box-shadow:0 3px 16px #0008}\n"
    "header{display:flex;justify-content:space-between;padding:7px "
    "10px;color:#dce7ef}\n"
    "#panels{display:grid;grid-template-columns:1fr 1fr;"
    "gap:3px}.panel{background:#101418;min-width:0}\n"
    ".panel span{display:block;padding:5px 9px;font-size:12px}.panel "
    "img{width:100%;aspect-ratio:16/9;display:block;"
    "object-fit:contain}\n"
    "button{border:0;border-radius:3px;background:#46535f;color:white;"
    "cursor:pointer}footer{padding:5px 9px;color:#acbcc8;"
    "font-size:11px}\n"
    "@media(max-width:800px){#compare{width:calc(100vw - 28px);top:6px;"
    "left:6px}}\n"
    '</style><iframe src="http://127.0.0.1:VIEWER_PORT" title="mjlab '
    'scene"></iframe>\n'
    '<section id="compare"><header><b>原视频 / Sim 同步对照</b><div><span '
    'id="time">连接中…</span> <button id="collapse">收起</button></div>'
    "</header>\n"
    '<div id="panels"><div class="panel"><span>原视频 · RGB</span><img '
    'id="real" alt="原视频当前帧"></div>\n'
    '<div class="panel"><span>Sim · 同相机第一视角</span><img id="sim" '
    'alt="mjlab 当前状态渲染"></div></div>\n'
    '<footer id="caption">同帧、同相机对照；参考轨迹与自由物理可在右侧切换。</footer></section>\n'
    "<script>\n"
    "let last=-1; const nodes=['real','sim'].map(id=>"
    "document.getElementById(id));\n"
    "document.getElementById('collapse').onclick=()=>{let "
    "p=document.getElementById('panels');p.hidden=!p.hidden;"
    "p.style.display=p.hidden?'none':'grid';"
    "document.getElementById('collapse').textContent=p.hidden?'展开':'收起'"
    "};\n"
    "async function tick(){try{let r=await fetch('/frame.json',"
    "{cache:'no-store'});let f=await r.json();\n"
    " if(f.version!==last && f.real){let images=await "
    "Promise.all(['real','sim'].map(async k=>{let im=new Image();"
    "im.src='data:image/jpeg;base64,'+f[k];await im.decode();return "
    "im.src}));\n"
    " images.forEach((src,i)=>nodes[i].src=src);"
    "document.getElementById('time').textContent=f.input_kind==='photos"
    "'?'照片 '+(f.frame+1):f.time.toFixed(2)+' s · 帧 '+f.frame;\n"
    " document.getElementById('caption').textContent=f.input_kind==='ph"
    "otos'?'输入照片与预测相机下的实际 mjlab "
    "渲染；右侧切换照片。':f.mode==='自由物理'?'源视频停在当前帧；Sim 已独立推进 "
    "'+f.physics_time.toFixed(2)+' s。':f.mode+' · 同帧、同相机渲染；拖动右侧时间轴比较。';"
    "last=f.version;}\n"
    " }catch(e){document.getElementById('time').textContent='等待渲染…'}set"
    "Timeout(tick,100)}tick();\n"
    "</script></html>"
)


class ComparisonView:
    """Display synchronized source imagery and rendered motion."""

    def __init__(self, demo, run, viewer_port):
        self.demo, self.run = demo, run
        from ego_sim.viewer.splats import SceneAppearance

        self.appearance = SceneAppearance(demo.cfg, run)
        self.input_kind = demo.cfg.get("comparison_input_kind", "video")
        self.payload, self.version = b"{}", 0
        source_width, source_height = map(int, demo.episode["image_size"])
        self.render_size = (480, round(480 * source_height / source_width))
        cfg = replace(
            demo.env.cfg.viewer,
            width=self.render_size[0],
            height=self.render_size[1],
            geom_group=(1, 1, 0, 1, 0, 1),
            site_group=(0, 0, 0, 0, 0, 0),
            enable_shadows=True,
        )
        self.renderer = OffscreenRenderer(demo.sim.mj_model, cfg, demo.scene)
        self.renderer.initialize()
        self.renderer._opt.geomgroup[:] = [1, 1, 0, 1, 0, 1]
        self.renderer._opt.geomgroup[2] = demo.cfg.get("render_background_mesh", False)
        self.renderer._opt.sitegroup[:] = 0
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.split("?")[0] == "/frame.json":
                    body, kind = owner.payload, "application/json"
                elif self.path == "/":
                    page = PAGE.replace("VIEWER_PORT", str(viewer_port))
                    if owner.input_kind == "photos":
                        page = page.replace("原视频", "输入照片")
                    body, kind = page.encode(), "text/html; charset=utf-8"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", viewer_port + 1), Handler)
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{viewer_port + 1}"

    @staticmethod
    def jpeg(pixels):
        buf = BytesIO()
        Image.fromarray(np.asarray(pixels, dtype=np.uint8)).save(buf, format="JPEG", quality=88)
        return base64.b64encode(buf.getvalue()).decode()

    def update(self, frame, mode="轨迹参考", physics_time=0.0):
        physics = mode == "自由物理"
        image = self.run.parent / "capture/images" / f"{frame:06d}.jpg"
        if not image.exists():
            return
        update_hand_meshes(self.renderer, self.demo.episode, frame)
        update_camera(self.renderer, self.demo.episode, frame)
        self.renderer._opt.geomgroup[3] = not physics
        self.renderer._opt.geomgroup[4] = physics
        self.renderer.update(self.demo.sim.data, camera="head/ego")
        rendered = self.appearance.render(self.renderer)
        with Image.open(image) as real:
            rgb = np.asarray(real.convert("RGB").resize(self.render_size))
        self.version += 1
        self.payload = json.dumps(
            {
                "version": self.version,
                "frame": int(frame),
                "input_kind": self.input_kind,
                "time": float(self.demo.episode["t"][frame]),
                "mode": mode,
                "physics_time": physics_time,
                "real": self.jpeg(rgb),
                "sim": self.jpeg(rendered),
            }
        ).encode()

    def close(self):
        self.http.shutdown()
        self.http.server_close()
        self.renderer.close()
