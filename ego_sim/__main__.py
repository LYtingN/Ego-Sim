"""Canonical CLI; load only the component selected by the caller."""
import argparse
import runpy
import sys

COMMANDS = {
    'workflow': 'scene_workflow',
    'bootstrap': 'scene_bootstrap',
    'photos': 'photo_pipeline',
    'assets': 'parametric_scene',
    'inventory': 'video_inventory',
    'plan': 'end_to_end',
    'preview': 'reference_gallery',
    'demo': 'demo_bundle',
    'cleanup': 'asset_maintenance',
    'models': 'model_stack',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=COMMANDS)
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    sys.argv = ['ego_sim.' + COMMANDS[args.command], *args.arguments]
    runpy.run_module(sys.argv[0], run_name='__main__')


if __name__ == '__main__':
    main()
