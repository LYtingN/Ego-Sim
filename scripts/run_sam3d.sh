#!/usr/bin/env bash
# Explicit child-process environment for upstream notebook/inference.py.
set -euo pipefail
if (( $# < 3 )); then
  echo 'Usage: run_sam3d.sh PYTHON CUDA_TOOLKIT_PREFIX --check|PYTHON_ARGUMENTS...' >&2
  exit 2
fi
sam3d_python=$1
sam3d_cuda_prefix=$2
shift 2
if [[ ! -x "$sam3d_python" || ! -x "$sam3d_cuda_prefix/bin/nvcc" || ! -f "$sam3d_cuda_prefix/include/cuda.h" ]]; then
  echo 'Provide an executable Python and an installed CUDA toolkit with bin/nvcc and include/cuda.h.' >&2
  exit 2
fi
sam3d_cuda_prefix=$(cd "$sam3d_cuda_prefix" && pwd -P)
# Upstream overwrites CUDA_HOME from CONDA_PREFIX at import time. Both variables
# deliberately point to the toolkit in this child; the chosen Python stays fixed.
export CUDA_HOME="$sam3d_cuda_prefix"
export CONDA_PREFIX="$sam3d_cuda_prefix"
echo "SAM 3D environment: CUDA_HOME=CONDA_PREFIX=$sam3d_cuda_prefix; Python=$sam3d_python" >&2
if [[ "$1" == --check ]]; then
  exec "$sam3d_python" - <<'PY'
import importlib, json, os, sys
modules=['torch','gradio','kaolin','pytorch3d','utils3d','seaborn','sam3d_objects']
result=dict(python=sys.executable,cuda_home=os.environ['CUDA_HOME'],conda_prefix=os.environ['CONDA_PREFIX'],imports={})
for name in modules:
    try:
        module=importlib.import_module(name)
        result['imports'][name]=dict(ok=True,version=getattr(module,'__version__',None))
    except Exception as exc:
        result['imports'][name]=dict(ok=False,error=f'{type(exc).__name__}: {exc}')
result['ready']=all(row['ok'] for row in result['imports'].values())
result['scope']='Import preflight only; no checkpoint loaded or GPU inference certified'
print(json.dumps(result,indent=2))
sys.exit(0 if result['ready'] else 1)
PY
fi
exec "$sam3d_python" "$@"
