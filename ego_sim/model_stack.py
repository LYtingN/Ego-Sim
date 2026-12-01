"""Inspect the single supported model stack without importing inference libraries."""
import argparse
import json
from pathlib import Path


def status(config):
    cfg = json.loads(config.read_text())
    if cfg['schema'] != 'ego_sim.model_stack.v1':
        raise ValueError('Invalid model stack')
    root = config.resolve().parent.parent
    rows = []
    for row in cfg['components']:
        paths = [root/p for p in row['required_files']]
        rows.append(dict(name=row['name'], role=row['role'], neural=row['neural'],
                         available=all(p.is_file() for p in paths),
                         missing=[str(p) for p in paths if not p.is_file()],
                         required_bytes=sum(p.stat().st_size for p in paths if p.is_file())))
    return dict(components=rows, ready=all(r['available'] for r in rows),
                learned_components=sum(r['neural'] for r in rows),
                demo_inference_models=0, models_loaded=False,
                scope='File availability only; does not certify inference accuracy or a CUDA runtime.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path,
                        default=Path(__file__).resolve().parents[1]/'configs/model-stack.json')
    print(json.dumps(status(parser.parse_args().config), ensure_ascii=False, indent=2))
