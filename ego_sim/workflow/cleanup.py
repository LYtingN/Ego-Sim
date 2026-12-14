"""Remove unreferenced generated runs using dependency closure and hash-bound plans."""

import argparse
import json
import os
import shutil
from collections import deque
from pathlib import Path

from ego_sim.io import read_json, sha256
from ego_sim.io import write_json_atomic as write_json


def strings(value):
    """Yield path candidates from nested records."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from strings(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from strings(item)


def run_name(path, runs):
    """Identify a generated run from a filesystem path."""
    try:
        relative = Path(path).resolve().relative_to(runs.resolve())
        return relative.parts[0] if relative.parts else None
    except ValueError:
        return None


def tree_inventory(folder):
    """Inventory files and symbolic links without deleting them."""
    if folder.is_file():
        stat = folder.stat()
        return {".": {"sha256": sha256(folder), "bytes": stat.st_size}}, stat.st_blocks * 512
    files, allocated, inodes = {}, 0, set()
    for directory, children, names in os.walk(folder, followlinks=False):
        for name in [*children, *names]:
            p = Path(directory) / name
            relative = str(p.relative_to(folder))
            if p.is_symlink():
                files[relative] = {"symlink": os.readlink(p)}
            elif p.is_file():
                stat = p.stat()
                files[relative] = {"sha256": sha256(p), "bytes": stat.st_size}
                key = (stat.st_dev, stat.st_ino)
                if key not in inodes:
                    allocated += stat.st_blocks * 512
                    inodes.add(key)
    return files, allocated


def dependencies(root, include_npz=()):
    """Trace references to other generated runs."""
    runs = root / "runs"
    if runs.is_symlink():
        raise ValueError("Refusing cleanup through a symlinked runs directory")
    nodes = {p.name: p for p in runs.iterdir() if p.is_dir() and not p.is_symlink()}
    for name in include_npz:
        path = runs / name
        if path.name != name or path.suffix != ".npz" or path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a generated NPZ filename directly under runs: {name}")
        nodes[name] = path
    edges = {name: set() for name in nodes}
    root_links = {p.name for p in root.iterdir() if p.is_symlink()}
    resolved = {}

    def add_edge(owner, path):
        # Keep the intermediate run as well when the referenced path is a link.
        lexical = Path(os.path.abspath(path)) if ".." in path.parts else path
        if lexical.is_relative_to(runs):
            parts = lexical.relative_to(runs).parts
            if parts and parts[0] in nodes and parts[0] != owner:
                edges[owner].add(parts[0])
        if path not in resolved:
            resolved[path] = run_name(path, runs) if path.exists() else None
        target = resolved[path]
        if target in nodes and target != owner:
            edges[owner].add(target)

    for name, folder in nodes.items():
        for directory, children, files in os.walk(folder, followlinks=False):
            for child in [*children, *files]:
                p = Path(directory) / child
                if p.is_symlink():
                    add_edge(name, p.parent / os.readlink(p))
            for filename in files:
                p = Path(directory) / filename
                if p.suffix != ".json" or p.is_symlink():
                    continue
                try:
                    record = read_json(p)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                for value in strings(record):
                    if len(value) > 4096 or "\n" in value or value.startswith(("https:", "http:")):
                        continue
                    # Bare names resolve inside this run (local links are scanned above).
                    if "/" not in value and value not in root_links:
                        continue
                    try:
                        add_edge(name, root / value)
                        if not os.path.isabs(value):
                            add_edge(name, p.parent / value)
                    except (OSError, ValueError):
                        continue
    return nodes, edges


def reachable(edges, keep):
    """Compute the dependency closure of protected runs."""
    todo, kept = deque(keep), set()
    while todo:
        node = todo.popleft()
        if node not in kept:
            kept.add(node)
            todo.extend(edges.get(node, []))
    return kept


def protected_runs(nodes):
    """Accepted evidence and a held writer lock are never cleanup targets."""
    from ego_sim.scene_workflow import writer_active

    reasons = {}
    for name, folder in nodes.items():
        why = set()
        for directory, _, files in os.walk(folder, followlinks=False):
            path = Path(directory)
            if "workflow.json" in files:
                try:
                    state = read_json(path / "workflow.json")
                    if state.get("current") is not None or any(
                        r.get("feedback", {}).get("decision", "").startswith("accept")
                        for r in state.get("revisions", [])
                    ):
                        why.add("accepted revision or selected rollback baseline")
                except (OSError, ValueError):
                    why.add("workflow metadata unreadable; manual inspection required")
            if "workflow.lock" in files and writer_active(path):
                why.add("held filesystem writer lock")
        if why:
            reasons[name] = sorted(why)
    return reasons


ACCEPTED_REASON = "accepted revision or selected rollback baseline"


def effective_protection(nodes, retirement):
    """Combine explicit protection with required dependencies."""
    protected = protected_runs(nodes)
    for name in retirement.get("accepted_runs", []):
        if name in protected:
            protected[name] = [why for why in protected[name] if why != ACCEPTED_REASON]
            if not protected[name]:
                del protected[name]
    return protected


def verify_replacement(root, retirement):
    """Verify the declared replacement before retirement."""
    if not retirement:
        return
    from ego_sim.viewer.bundle import status

    path = root / retirement["replacement_bundle"]
    if not retirement.get("reason", "").strip() or not retirement.get("accepted_runs"):
        raise ValueError("Explicit retirement reason and run names required")
    if sha256(path / "bundle.json") != retirement["manifest_sha256"] or not status(path)["complete"]:
        raise ValueError("Replacement bundle changed or incomplete")


def plan(
    root, keep_paths, output, retire_accepted=None, retirement_reason=None, replacement_bundle=None, include_npz=()
):
    """Build a reviewable cleanup plan."""
    root = root.resolve()
    nodes, edges = dependencies(root, include_npz)
    keep = {run_name(p if p.is_absolute() else root / p, root / "runs") for p in keep_paths}
    if None in keep or not keep <= set(nodes):
        raise ValueError("Every keep root must identify an existing generated run")
    retirement = {}
    if retire_accepted:
        names = set(retire_accepted)
        protected = protected_runs(nodes)
        if not retirement_reason or not replacement_bundle or not names <= set(protected):
            raise ValueError(
                "Retiring accepted runs requires existing protected names, an explicit reason and a replacement bundle"
            )
        if any(ACCEPTED_REASON not in protected[n] for n in names):
            raise ValueError("Only accepted protection may be retired; writer locks stay protected")
        replacement = (root / replacement_bundle).resolve()
        if run_name(replacement, root / "runs") not in keep:
            raise ValueError("Replacement bundle must be an explicit keep root")
        retirement = dict(
            accepted_runs=sorted(names),
            reason=retirement_reason,
            replacement_bundle=str(replacement.relative_to(root)),
            manifest_sha256=sha256(replacement / "bundle.json"),
        )
        verify_replacement(root, retirement)
    protected = effective_protection(nodes, retirement)
    explicit_keep = keep.copy()
    keep.update(protected)
    live = reachable(edges, keep)
    targets = []
    for name in sorted(set(nodes) - live):
        inventory, size = tree_inventory(nodes[name])
        targets.append(dict(path=str(nodes[name].relative_to(root)), allocated_bytes=size, files=inventory))
    report = dict(
        schema="ego_sim.asset_cleanup_plan.v1",
        root=str(root),
        keep_roots=sorted(keep),
        explicit_keep_roots=sorted(explicit_keep),
        automatic_protection=protected,
        retained_closure=sorted(live),
        dependencies={k: sorted(v) for k, v in edges.items()},
        targets=targets,
        allocated_bytes=sum(t["allocated_bytes"] for t in targets),
        scope="Unreferenced generated runs only; captures, model checkpoints and runtimes remain",
        retirement=retirement,
        include_npz=sorted(set(include_npz)),
        applied=False,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    return {k: v for k, v in report.items() if k not in {"targets", "dependencies"}} | {
        "targets": [t["path"] for t in targets]
    }


def apply(plan_path):
    """Apply a reviewed cleanup plan after rechecking its inputs."""
    report = read_json(plan_path)
    if report["applied"]:
        return dict(deleted=report["deleted"], allocated_bytes=report["allocated_bytes"], already_applied=True)
    root = Path(report["root"]).resolve()
    retirement = report.get("retirement", {})
    verify_replacement(root, retirement)
    deleted = set(report.get("deleted", []))
    included = [name for name in report.get("include_npz", []) if "runs/" + name not in deleted]
    nodes, edges = dependencies(root, included)
    if not set(report["keep_roots"]) <= set(nodes):
        raise ValueError("A retained root disappeared after planning")
    # New runs were never approved for deletion. Their dependencies must also survive.
    planned = {Path(t["path"]).name for t in report["targets"]}
    live = reachable(
        edges, (set(nodes) - planned) | set(report["keep_roots"]) | set(effective_protection(nodes, retirement))
    )
    targets = []
    for target in report["targets"]:
        path = root / target["path"]
        if target["path"] in report.get("deleted", []):
            if path.exists() or path.is_symlink():
                raise ValueError(f"Deleted path was recreated; make a new plan: {path}")
            continue
        # Only direct real children of runs may be removed; never follow a link.
        if (
            path != nodes.get(path.name)
            or path.is_symlink()
            or path.name in live
            or (path.name in included) != path.is_file()
        ):
            raise ValueError(f"Target is unsafe or now reachable: {path}")
        current, _ = tree_inventory(path)
        if current != target["files"]:
            raise ValueError(f"Target changed after planning: {path}")
        targets.append(path)
    deleted = list(report.get("deleted", []))
    for path in targets:
        if path.name in included:
            path.unlink()
        else:
            shutil.rmtree(path)
        deleted.append(str(path.relative_to(root)))
        report["deleted"] = deleted
        write_json(plan_path, report)
    report["applied"] = True
    write_json(plan_path, report)
    return dict(deleted=deleted, allocated_bytes=report["allocated_bytes"], preserved_runs=sorted(live))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    q = sub.add_parser("plan")
    q.add_argument("--root", type=Path, default=Path.cwd())
    q.add_argument("--keep", nargs="+", type=Path, required=True)
    q.add_argument("--output", type=Path, required=True)
    q.add_argument(
        "--include-npz",
        nargs="+",
        default=[],
        metavar="NAME",
        help="Also consider these generated NPZ filenames directly under runs, subject to dependency checks",
    )
    q.add_argument(
        "--retire-accepted", nargs="+", help="Explicitly superseded accepted run names; never bypasses a writer lock"
    )
    q.add_argument("--retirement-reason", help="Record the explicit user instruction superseding normal retention")
    q.add_argument("--replacement-bundle", type=Path, help="Verified self-contained replacement retained by this plan")
    a = sub.add_parser("apply")
    a.add_argument("plan", type=Path)
    args = p.parse_args()
    result = (
        plan(
            args.root,
            args.keep,
            args.output,
            args.retire_accepted,
            args.retirement_reason,
            args.replacement_bundle,
            args.include_npz,
        )
        if args.action == "plan"
        else apply(args.plan)
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
