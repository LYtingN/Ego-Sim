#!/usr/bin/env bash
set -euo pipefail
scene_repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$scene_repo_root"
scene_run="${1:-}"
if [[ -z "$scene_run" ]]; then
  if [[ ! -f configs/viewer-default.json ]]; then
    echo 'Usage: bash scripts/view_mesh_scene.sh <demo-or-run> [port] [episode]' >&2
    echo 'No demo is bundled with the source release. See README.md to build or load one.' >&2
    exit 2
  fi
  scene_run="$(python3 -c 'import json; print(json.load(open("configs/viewer-default.json"))["run"])')"
fi
scene_port="${2:-8788}"
scene_episode="${3:-}"
scene_python="${MJLAB_PYTHON:-}"
if [[ -z "$scene_python" ]]; then
  if [[ -x "$scene_repo_root/.venv-sim/bin/python" ]]; then
    scene_python="$scene_repo_root/.venv-sim/bin/python"
  elif [[ -x "$scene_repo_root/../Ego-Joint-QGF/.venv/bin/python" ]]; then
    # Compatibility for existing local installations; never required in a clone.
    scene_python="$scene_repo_root/../Ego-Joint-QGF/.venv/bin/python"
  else
    scene_python=python3
  fi
fi
export LIBGL_ALWAYS_SOFTWARE=1 EGL_PLATFORM=surfaceless MUJOCO_GL=egl
export MPLCONFIGDIR=/tmp/ego-mpl WARP_CACHE_PATH=/tmp/ego-warp
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
if [[ -f "$scene_run/gallery.json" ]]; then
  "$scene_python" -c 'import socket; s=socket.socket(); s.close()'
  scene_args=("$scene_python" -m ego_sim.viewer.gallery serve "$scene_run" --port "$scene_port")
  if [[ -n "$scene_episode" ]]; then scene_args+=(--episode "$scene_episode"); fi
  exec "${scene_args[@]}"
fi
if [[ -f "$scene_run/workflow.json" ]]; then
  scene_run="$("$scene_python" - "$scene_run" "$scene_episode" <<'PY'
from pathlib import Path
import sys
from ego_sim.scene_workflow import resolve_scene
resolved=resolve_scene(Path(sys.argv[1]).resolve(),sys.argv[2] or None)
scope='含交互物体资产' if resolved['capabilities']['object_asset'] else '仅轨迹／背景，无交互物体资产'
if resolved['capabilities']['object_initialization_only']:
    scope='含交互物体（初始摆放；本片段物体轨迹未恢复）'
print(f"当前片段：{resolved['episode']} · {scope}",file=sys.stderr)
print(resolved['scene'])
PY
  )"
fi
# Fail before loading the model if this terminal cannot create local sockets.
"$scene_python" -c 'import socket; s=socket.socket(); s.close()'
exec "$scene_python" -m ego_sim.viewer.replay "$scene_run" --port "$scene_port" --paused --open
