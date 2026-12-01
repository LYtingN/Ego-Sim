import json
from pathlib import Path

import numpy as np
import pytest

from ego_sim.contact_events import compile_events
from ego_sim.scene_diagnostics import sha256




def test_event_contract_requires_reviewed_evidence_and_preserves_intervals(tmp_path):
    source = tmp_path/'frame.npz'; np.savez(source, t=1.)
    sheet = tmp_path/'sheet.jpg'; sheet.write_bytes(b'source contact sheet')
    rows = [dict(index=i,time_s=float(i),source=str(source),sha256=sha256(source)) for i in range(8)]
    observation = dict(episodes=[dict(id='example',sheet='sheet.jpg',sheet_sha256=sha256(sheet),rows=rows)])
    (tmp_path/'observations.json').write_text(json.dumps(observation))
    labels = dict(observations_sha256=sha256(tmp_path/'observations.json'),episodes=[dict(id='example',acting_hand='right',
        reviewer='test',observations=['Right-hand transfer'],sheet_sha256=sha256(sheet),events={n:dict(source_indices=[2*i,2*i+1],
            confidence='medium',observation='Visual bracket') for i,n in enumerate(['first_contact','lift_off','set_down','release'])})])
    annotations = tmp_path/'annotations.json'; annotations.write_text(json.dumps(labels))
    result = compile_events(annotations,tmp_path,tmp_path/'events.json')['episodes'][0]
    assert result['contact_certain_interval_s']==[1.,6.]
    assert not result['event_times_are_exact']
    sheet.write_bytes(b'changed evidence')
    with pytest.raises(ValueError,match='contact sheet'):compile_events(annotations,tmp_path,tmp_path/'bad.json')












