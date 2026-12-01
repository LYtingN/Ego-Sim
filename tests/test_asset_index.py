import json
import pytest

from ego_sim.asset_index import export_asset_index
from ego_sim.scene_diagnostics import sha256


def test_export_restores_downstream_asset_paths_without_geometry_changes(tmp_path):
    source=tmp_path/'original';source.mkdir();can=source/'vessel.npz';can.write_bytes(b'original object mesh')
    table=source/'table.npz';table.write_bytes(b'original furniture');bg=source/'scan.npz';bg.write_bytes(b'background')
    scene=tmp_path/'export';folder=scene/'motion/mjlab';folder.mkdir(parents=True)
    (scene/'parameters.json').write_text(json.dumps(dict(episodes=[dict(id='motion')])))
    (folder/'scene.json').write_text(json.dumps(dict(object={'asset_npz':str(can)},background_asset_npz=str(bg),
        physical_scene={'static_objects':[dict(name='support',asset_npz=str(table))]})))
    before=sha256(folder/'scene.json');index=export_asset_index(scene)
    assert set(index)=={'vessel','support','background'}
    assert (scene/'assets/support.npz').resolve()==table
    assert (scene/'assets/vessel.npz').read_bytes()==can.read_bytes()
    assert sha256(folder/'scene.json')==before
    with pytest.raises(ValueError,match='fresh export'):export_asset_index(scene)


def test_shared_asset_name_cannot_silently_pick_another_geometry(tmp_path):
    episodes=[]
    for name in ['first','second']:
        folder=tmp_path/name/'mjlab';folder.mkdir(parents=True)
        mesh=folder/'different.npz';mesh.write_text(name)
        (folder/'scene.json').write_text(json.dumps(dict(object={'asset_npz':'different.npz','asset_id':'object'})))
        episodes.append(dict(id=name))
    (tmp_path/'parameters.json').write_text(json.dumps(dict(episodes=episodes)))
    with pytest.raises(ValueError,match='different geometry'):export_asset_index(tmp_path)
    assert not (tmp_path/'assets').exists()
