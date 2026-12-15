"""Inspect default and optional model files without importing inference libraries."""

import argparse
import json
from pathlib import Path

from ego_sim import ROOT


def status(config):
    """Report model file availability without loading checkpoints."""
    cfg = json.loads(config.read_text())
    if cfg["schema"] != "ego_sim.model_stack.v1":
        raise ValueError("Invalid model stack")
    root = config.resolve().parent.parent
    rows = []
    for row in cfg["components"]:
        paths = [root / p for p in row["required_files"]]
        rows.append(
            dict(
                name=row["name"],
                role=row["role"],
                neural=row["neural"],
                optional=row.get("optional", False),
                inventory_pending=not bool(paths),
                available=bool(paths) and all(p.is_file() for p in paths),
                missing=[str(p) for p in paths if not p.is_file()],
                required_bytes=sum(p.stat().st_size for p in paths if p.is_file()),
            )
        )
    return dict(
        components=rows,
        ready=all(r["available"] for r in rows if not r["optional"]),
        optional_ready=all(r["available"] for r in rows if r["optional"]),
        learned_components=sum(r["neural"] for r in rows),
        demo_inference_models=0,
        models_loaded=False,
        scope="File availability only; does not certify inference accuracy or a CUDA runtime.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/model-stack.json")
    parser.add_argument(
        "--runtimes", type=Path, help="Also check a shared runtime JSON profile and Pi4 CUDA availability"
    )
    parser.add_argument("--segmentation-backend", choices=["grounded_sam2", "sam3"], default="grounded_sam2")
    parser.add_argument(
        "--preflight", choices=["synthetic", "public", "own"], help="Check only the selected workflow stages"
    )
    args = parser.parse_args()
    if args.preflight != "synthetic" and not args.config.is_file():
        parser.error("Missing model inventory. Use an editable checkout or pass --config configs/model-stack.json.")
    if args.preflight:
        from ego_sim.workflow.preflight import check

        report = check(args.preflight, args.config, args.runtimes, args.segmentation_backend)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        raise SystemExit(0 if report["ready"] else 1)
    report = status(args.config)
    if args.runtimes:
        from ego_sim.workflow.runtime import probe, resolve_runtimes

        cfg = {"runtimes": str(args.runtimes.resolve())}
        report["runtime_check"] = probe(
            resolve_runtimes(cfg, Path.cwd()), segmentation_backend=args.segmentation_backend
        )
        report["ready"] &= report["runtime_check"]["ready"]
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.runtimes and not report["ready"]:
        raise SystemExit(1)
