"""Build a portable asset index for a fresh exported scene, without copying meshes."""
from pathlib import Path
import re

from .scene_diagnostics import read_json,sha256,write_json


def export_asset_index(scene):
    scene=Path(scene);params=read_json(scene/'parameters.json');assets={};episodes=[]
    if (scene/'assets').exists():raise ValueError('Asset index requires a fresh export; never rewrite an accepted asset folder')
    for entry in params['episodes']:
        folder=scene/entry['id']/'mjlab';cfg=read_json(folder/'scene.json');references={}
        objects=list(cfg.get('physical_scene',{}).get('static_objects',[]))
        dynamic=cfg.get('object',{})
        if dynamic.get('asset_npz'):
            objects.append(dict(dynamic,name=dynamic.get('asset_id',Path(dynamic['asset_npz']).stem)))
        for obj in objects:
            if obj.get('asset_npz'):references[obj['name']]=(folder/obj['asset_npz']).resolve()
        if cfg.get('background_asset_npz'):references['background']=(folder/cfg['background_asset_npz']).resolve()
        for name,path in references.items():
            if not re.fullmatch(r'[A-Za-z0-9_.-]+',name) or name in ('.','..'):raise ValueError('Unsafe asset identity')
            digest=sha256(path)
            if name in assets and assets[name]['sha256']!=digest:
                raise ValueError(f'Shared-scene asset identity has different geometry: {name}')
            assets[name]=dict(source=str(path),sha256=digest,file=f'{name}.npz')
        episodes.append(dict(id=entry['id'],assets=sorted(references)))
    dest=scene/'assets';dest.mkdir()
    for value in assets.values():(dest/value['file']).symlink_to(value['source'])
    write_json(dest/'index.json',dict(schema='ego_sim.scene_assets.v1',assets=assets,episodes=episodes,
        scope='same immutable meshes as scene.json; no geometry or scale modification'))
    params['asset_index']='assets/index.json';write_json(scene/'parameters.json',params)
    return assets
