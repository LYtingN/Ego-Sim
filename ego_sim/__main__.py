"""Canonical CLI; load only the component selected by the caller."""

import argparse
import runpy
import sys

COMMANDS = {
    "world": "worlds.cli",
    "workflow": "scene_workflow",
    "bootstrap": "workflow.bootstrap",
    "photos": "perception.photos",
    "assets": "geometry.parametric",
    "inventory": "perception.video",
    "plan": "workflow.plan",
    "preview": "viewer.gallery",
    "demo": "viewer.bundle",
    "retarget": "motion.retarget",
    "cleanup": "workflow.cleanup",
    "models": "workflow.models",
}


def main():
    """Dispatch the selected CLI command without importing unrelated optional runtimes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    sys.argv = ["ego_sim." + COMMANDS[args.command], *args.arguments]
    runpy.run_module(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
