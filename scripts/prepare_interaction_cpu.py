"""Create a small CPU overlay without changing shared virtual environments."""

import argparse
import json
import os
import subprocess
import sys
import venv
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--output", type=Path, default=Path(".venv-interaction-cpu"))
p.add_argument(
    "--sites",
    nargs="+",
    type=Path,
    required=True,
    help="Existing compatible site-packages directories, CPU torch/vision first",
)
a = p.parse_args()
sites = [x.resolve() for x in a.sites]
if not all(x.is_dir() for x in sites):
    raise SystemExit("A dependency site directory is missing; supply --sites in CPU torch/vision first order")
output = a.output.absolute()
if not output.exists():
    venv.EnvBuilder(with_pip=False).create(output)
folder = next((output / "lib").glob("python*/site-packages"))
(folder / "ego_dependencies.pth").write_text("".join(str(s) + "\n" for s in sites))
# Keep the venv executable path: resolving its symlink silently drops the overlay.
python = output / "bin/python"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/ego-mpl")
os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/ego-yolo")
subprocess.run(
    [
        str(python),
        "-c",
        (
            "import torch, torchvision, smplx, roma, ultralytics; "
            "print(torch.__version__, torchvision.__version__); "
            "assert torchvision.extension._has_ops()"
        ),
    ],
    check=True,
)
(output / "ego-overlay.json").write_text(
    json.dumps({"base_python": sys.version, "sites": [str(x) for x in sites]}, indent=2) + "\n"
)
print(python)
