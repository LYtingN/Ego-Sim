import json
import subprocess
import sys

import pytest

from ego_sim.runtime_snapshot import freeze
from ego_sim.scene_diagnostics import sha256
from ego_sim.scene_workflow import file_hashes,verify_sources


def test_run_imports_frozen_external_code_while_assets_remain_hash_bound(tmp_path):
    source=tmp_path/'external';source.mkdir();(source/'meaning.py').write_text('VALUE=7\n')
    (source/'mesh.bin').write_bytes(b'original mesh')
    run=tmp_path/'run';run.mkdir()
    cfg=dict(adapter=dict(root=str(source)),dependency_snapshot=dict(roots=[dict(id='runtime',source=str(source),
        include=['*.py','*.bin'],bindings=['adapter.root'])]))
    result=freeze(cfg,run);frozen=run/'dependency-snapshot'
    (run/'source-snapshot').mkdir();(run/'request.json').write_text(json.dumps(result))
    state=dict(source_sha256={},request_sha256=sha256(run/'request.json'),code_sha256={},dependency_sha256=file_hashes(frozen))
    (source/'meaning.py').write_text('VALUE=999\n')
    verify_sources(run,state)
    output=subprocess.check_output([sys.executable,'-c',
        'import sys;sys.path.insert(0,sys.argv[1]);import meaning;print(meaning.VALUE)',result['adapter']['root']],text=True,
        env={'PYTHONDONTWRITEBYTECODE':'1'})
    assert output.strip()=='7'
    assert (frozen/'runtime/mesh.bin').is_symlink()
    (source/'mesh.bin').write_bytes(b'changed mesh')
    with pytest.raises(ValueError,match='runtime dependency changed'):verify_sources(run,state)


def test_snapshot_binds_list_paths_and_detects_modified_frozen_python(tmp_path):
    source=tmp_path/'package';source.mkdir();(source/'model.py').write_text('N=1\n')
    run=tmp_path/'run';run.mkdir()
    cfg=dict(adapter=dict(python_paths=[str(source)]),dependency_snapshot=dict(roots=[dict(id='pkg',source=str(source),
        include=['*.py'],bindings=['adapter.python_paths.0'])]))
    result=freeze(cfg,run)
    assert result['adapter']['python_paths'][0]==str(run/'dependency-snapshot/pkg')
    manifest=json.loads((run/'dependency-snapshot/manifest.json').read_text())
    assert manifest['roots'][0]['files']['model.py']['kind']=='copied_python'
    assert cfg['adapter']['python_paths'][0]==str(source)
    (run/'source-snapshot').mkdir();(run/'request.json').write_text(json.dumps(result))
    state=dict(source_sha256={},request_sha256=sha256(run/'request.json'),code_sha256={},
        dependency_sha256=file_hashes(run/'dependency-snapshot'))
    (run/'dependency-snapshot/pkg/model.py').write_text('N=2\n')
    with pytest.raises(ValueError,match='runtime dependency changed'):verify_sources(run,state)
