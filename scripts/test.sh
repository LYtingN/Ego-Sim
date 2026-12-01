#!/usr/bin/env bash
set -euo pipefail
test_repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$test_repo_root"
export MUJOCO_GL="${MUJOCO_GL:-egl}" EGL_PLATFORM="${EGL_PLATFORM:-surfaceless}"
export LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/ego-mpl}" WARP_CACHE_PATH="${WARP_CACHE_PATH:-/tmp/ego-warp}"
test_python="${EGO_SIM_TEST_PYTHON:-}"
if [[ -z "$test_python" ]]; then
  if [[ -x "$test_repo_root/.venv-interaction-cpu/bin/python" ]]; then
    test_python="$test_repo_root/.venv-interaction-cpu/bin/python"
  else
    test_python=python3
  fi
fi
exec "$test_python" - "$@" <<'PY'
import sys
import pytest
raise SystemExit(pytest.main(sys.argv[1:] or ['-q']))
PY
