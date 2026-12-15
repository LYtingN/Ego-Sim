"""Build a trusted Python world module or verify its recorded artifacts."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path

from . import World


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def check_split(root):
    split = json.loads((root / "split.json").read_text())
    files = {f.name for f in (root / "fit").iterdir()}
    if not files or files != {k for k, v in split.items() if v[1] == "fit"}:
        raise ValueError("fit inputs differ from the declared split")
    for name in files:
        f = root / "fit" / name
        if f.is_symlink() or digest(f) != split[name][0]:
            raise ValueError(f"changed fit input {name}")
    return digest(root / "split.json")


def build(module, root, out):
    import mujoco as mj

    split = check_split(root)
    author = importlib.import_module(module)
    if out.resolve().is_relative_to(root.resolve() / "fit"):
        raise ValueError("output inside fit directory")
    out.mkdir(parents=True, exist_ok=False)
    w = World()
    provenance = author.author(w, root, out)
    if not provenance.get("observations") or not provenance.get("priors"):
        raise ValueError("author must identify observations and prior assumptions")
    xml = out / "scene.xml"
    xml.write_text(w.xml())
    m = mj.MjModel.from_xml_path(str(xml.resolve()))
    sources = Path(author.__file__).parent
    records = {f.name: digest(f) for f in sources.iterdir() if f.suffix in (".py", ".json")}
    (out / "provenance.json").write_text(
        json.dumps(
            dict(
                module=module,
                split_sha256=split,
                author_files=records,
                builder_sha256=digest(Path(__file__).with_name("builder.py")),
                mujoco=mj.__version__,
                geometry_count=m.ngeom,
                joint_count=m.njnt,
                evidence=provenance,
                status="candidate",
            ),
            indent=2,
        )
    )
    if check_split(root) != split:
        raise ValueError("authoring modified inputs")
    artifacts = {f.name: digest(f) for f in out.iterdir() if f.is_file()}
    (out / "artifacts.json").write_text(json.dumps(artifacts, indent=2))
    return artifacts


def verify(out):
    artifacts = json.loads((out / "artifacts.json").read_text())
    for name, expected in artifacts.items():
        if Path(name).name != name or (out / name).is_symlink() or digest(out / name) != expected:
            raise ValueError(f"changed artifact {name}")
    if not {"scene.xml", "provenance.json"} <= artifacts.keys():
        raise ValueError("missing required artifacts")
    return artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="op")
    create = sub.add_parser("build", help="Execute a trusted local module (arbitrary Python, not sandboxed)")
    create.add_argument("module")
    create.add_argument("inputs", type=Path)
    create.add_argument("output", type=Path)
    sub.add_parser("verify").add_argument("output", type=Path)
    replay = sub.add_parser("replay", help="Compare recorded episodes with three-point trajectories")
    replay.add_argument("request", type=Path)
    replay.add_argument("output", type=Path)
    replay.add_argument("--preview", action="store_true")
    author = sub.add_parser("compose", help="Build physical worlds from frozen replays and room descriptions")
    author.add_argument("request", type=Path)
    author.add_argument("output", type=Path)
    a = parser.parse_args()
    if a.op == "compose":
        from ego_sim.worlds.compose import compose

        compose(a.request, a.output)
        return
    if a.op == "replay":
        from ego_sim.viewer.point_review import review

        review(a.request, a.output, a.preview)
        return
    print(json.dumps(build(a.module, a.inputs, a.output) if a.op == "build" else verify(a.output), indent=2))


if __name__ == "__main__":
    main()
