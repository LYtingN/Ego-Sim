"""Freeze local and external code; bind shared non-code assets by hash."""

import copy
import shutil
from pathlib import Path

from ego_sim import ROOT
from ego_sim.io import sha256, write_json


def snapshot(output):
    """Snapshot the requested runtime dependencies."""
    root = ROOT / "ego_sim"
    hashes = {}
    for p in sorted(root.rglob("*.py")):
        relative = p.relative_to(root)
        dst = output / "source-snapshot/ego_sim" / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
        hashes[str(relative)] = sha256(p)
    return hashes


def binding_parent(cfg, binding):
    """Locate the container and key for a dependency binding."""
    parts = binding.split(".")
    parent = cfg
    for part in parts[:-1]:
        parent = parent[int(part)] if isinstance(parent, list) else parent[part]
    return parent, int(parts[-1]) if isinstance(parent, list) else parts[-1]


def freeze(cfg, run):
    """Freeze the declared dependencies and bind the request to their snapshots."""
    spec = cfg.get("dependency_snapshot")
    if not spec:
        return cfg
    cfg = copy.deepcopy(cfg)
    root = run / "dependency-snapshot"
    root.mkdir(exist_ok=False)
    records = []
    names = set()
    for row in spec["roots"]:
        identity = row["id"]
        source = Path(row["source"]).resolve()
        if not identity or Path(identity).name != identity or identity in {".", ".."} or identity in names:
            raise ValueError("Dependency IDs must be unique directory names")
        names.add(identity)
        dest = root / identity
        files = set()
        for pattern in row["include"]:
            files.update(p for p in source.glob(pattern) if p.is_file())
        files = {p for p in files if "__pycache__" not in p.parts and p.suffix != ".pyc"}
        if not files:
            raise ValueError(f"No dependency files matched: {identity}")
        manifest = {}
        for path in sorted(files):
            relative = path.relative_to(source)
            target = dest / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            before = sha256(path)
            if path.suffix in {".py", ".pyi"}:
                shutil.copy2(path, target)
                kind = "copied_python"
            else:
                target.symlink_to(path.resolve())
                kind = "shared_asset"
            if sha256(target) != before or sha256(path) != before:
                raise ValueError(f"External dependency changed during snapshot: {path}")
            manifest[str(relative)] = dict(sha256=before, kind=kind, source=str(path.resolve()))
        for binding in row["bindings"]:
            parent, key = binding_parent(cfg, binding)
            if Path(parent[key]).resolve() != source:
                raise ValueError(f"Dependency binding does not match its source: {binding}")
            parent[key] = str(dest.resolve())
        records.append(
            dict(
                id=identity, source=str(source), snapshot=str(dest.resolve()), bindings=row["bindings"], files=manifest
            )
        )
    write_json(root / "manifest.json", dict(schema="ego_sim.runtime_snapshot.v1", roots=records))
    cfg["dependency_snapshot"]["manifest"] = str((root / "manifest.json").resolve())
    return cfg
