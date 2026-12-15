"""Create the RGB-only workspace. Metadata, reference surfaces and camera files are not inputs."""

import hashlib
import json
import sys
from pathlib import Path


def prepare(source, root):
    root.mkdir(parents=True, exist_ok=False)
    (root / "fit").mkdir()
    inputs = {}
    for i in range(564):
        name = f"{i:05d}.png"
        frame = (source / name).read_bytes()
        use = i % 5 != 3
        if use:
            (root / "fit" / name).write_bytes(frame)
        inputs[name] = [hashlib.sha256(frame).hexdigest(), "fit" if use else "test"]
    (root / "split.json").write_text(json.dumps(inputs, indent=2))


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
