"""Closed support geometry. Visible surfaces are the collision surfaces."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def add_pallet_and_floor(spec, cfg, floor_rgb=None):
    if 'floor_z_m' not in cfg:
        return
    floor = cfg['floor_z_m']
    spec.worldbody.add_geom(name='ground', type=mujoco.mjtGeom.mjGEOM_PLANE,
                           pos=(0,0,floor), size=(3,3,.05), rgba=(.34,.36,.38,0 if floor_rgb is not None else 1),
                           contype=6, conaffinity=1, group=5, friction=(.7,.005,.0001),
                           solref=(.004,1),solimp=(.95,.99,.001,.5,2))
    if floor_rgb is not None:
        spec.add_texture(name='concrete',type=mujoco.mjtTexture.mjTEXTURE_2D,
                         width=floor_rgb.shape[1],height=floor_rgb.shape[0],nchannel=3,data=floor_rgb[::-1].ravel())
        material=spec.add_material(name='floor_surface',specular=0,shininess=0,reflectance=0)
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB]='concrete'
        spec.add_mesh(name='floor_visual',uservert=np.ravel([[-2.5,-2.5,0],[2.5,-2.5,0],[2.5,2.5,0],[-2.5,2.5,0]]),
                      userface=[0,1,2,0,2,3],usertexcoord=[0,0,1,0,1,1,0,1],userfacetexcoord=[0,1,2,0,2,3],
                      inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        spec.worldbody.add_geom(name='floor_visual',type=mujoco.mjtGeom.mjGEOM_MESH,meshname='floor_visual',
                               pos=(0,0,floor),material='floor_surface',contype=0,conaffinity=0,group=5)

    if 'pallet_center' not in cfg:
        return
    center=np.asarray(cfg['pallet_center'])
    width,length=cfg['pallet_size']
    rotation=Rotation.from_euler('z',cfg['pallet_yaw'])
    quat=rotation.as_quat(scalar_first=True)
    thickness=cfg['pallet_deck_thickness_m']

    def board(name, position, size, color):
        spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX,
                               pos=center+rotation.apply(position), quat=quat,
                               size=np.asarray(size)/2, rgba=(*color,1.),
                               contype=6, conaffinity=1, group=5, friction=(.7,.005,.0001),
                               solref=(.004,1),solimp=(.95,.99,.001,.5,2))

    # Seven deck boards preserve the real pallet openings instead of replacing
    # them by a filled bounding box. The unseen lower support is a proxy.
    count=cfg.get('pallet_deck_boards',7)
    for i in range(count):
        board(f'pallet_deck_{i}', [(i-(count-1)/2)*width/count,0,-thickness/2],
              [width/count*cfg.get('pallet_board_fill',.76),length,thickness], (.39,.20,.16) if i % 2 else (.48,.34,.21))
    for y in [-length*.38,0,length*.38]:
        board(f'pallet_cross_{y:.3f}', [0,y,-thickness*1.5],
              [width,.08,thickness], (.40,.29,.17))
    leg_height = center[2]-2*thickness-floor
    for x in [-width*.40,width*.40]:
        for y in [-length*.38,length*.38]:
            board(f'pallet_support_{x:.3f}_{y:.3f}', [x,y,-2*thickness-leg_height/2],
                  [.07,.08,leg_height], (.33,.25,.18))
