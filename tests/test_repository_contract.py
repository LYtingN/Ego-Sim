"""Guard the supported stack and lazy CLI after retiring alternate pipelines."""
import ast
import json
from pathlib import Path
import subprocess
import sys

import pytest

from ego_sim.model_stack import status
from ego_sim.scene_workflow import normalize_request


def test_cli_help_does_not_import_inference_or_simulator_libraries():
    code = '''
import runpy, sys
sys.argv = ['ego_sim', '--help']
try:
    runpy.run_module('ego_sim', run_name='__main__')
except SystemExit as result:
    assert result.code == 0
assert not {'torch', 'transformers', 'mujoco', 'open3d'} & sys.modules.keys()
'''
    subprocess.run([sys.executable, '-c', code], check=True, capture_output=True)


def test_model_inventory_reports_missing_assets_without_loading_them(tmp_path):
    config = tmp_path/'configs/stack.json'
    config.parent.mkdir()
    config.write_text(json.dumps(dict(schema='ego_sim.model_stack.v1', components=[
        dict(name='example', role='test', neural=True, required_files=['models/example.bin'])])))
    report = status(config)
    assert not report['ready'] and report['components'][0]['missing']
    assert not report['models_loaded'] and report['demo_inference_models'] == 0
    asset = tmp_path/'models/example.bin'
    asset.parent.mkdir()
    asset.write_bytes(b'file availability is not a neural inference test')
    assert status(config)['ready']


@pytest.mark.parametrize('pipeline', ['robot_bridge', 'robot_retarget', 'free_grasp', 'contact_repair'])
def test_retired_pipeline_cannot_launch_through_current_agent_catalog(tmp_path, pipeline):
    config = tmp_path/'request.json'
    config.write_text(json.dumps(dict(schema='ego_sim.scene_workflow.v1', pipeline=pipeline)))
    with pytest.raises(ValueError, match='Unknown workflow pipeline'):
        normalize_request(config)


def test_active_python_imports_and_subprocess_targets_survive_pruning():
    root = Path(__file__).resolve().parents[1]
    modules = {p.stem for p in (root/'ego_sim').glob('*.py')}
    missing = []
    for path in [*(root/'ego_sim').glob('*.py'), *(root/'scripts').glob('*.py')]:
        for node in ast.walk(ast.parse(path.read_text())):
            target = None
            if isinstance(node, ast.ImportFrom):
                if node.level and node.module:
                    target = node.module.split('.')[0]
                elif (node.module or '').startswith('ego_sim.'):
                    target = node.module.split('.')[1]
            # Exact module names passed to `python -m`, not schema identifiers.
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                parts = node.value.split('.')
                if len(parts) == 2 and parts[0] == 'ego_sim' and parts[1].isidentifier():
                    target = parts[1]
            if target and target not in modules:
                missing.append((path.name, node.lineno, target))
    assert not missing
