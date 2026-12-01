from copy import deepcopy

import numpy as np
import pytest

from ego_sim.rigid_observations import source_files, verify_image_observation_reuse


@pytest.fixture
def inputs(tmp_path):
    video=tmp_path/'source.mp4';video.write_bytes(b'original video')
    checkpoint=tmp_path/'sam.pt';checkpoint.write_bytes(b'original weights')
    raw=tmp_path/'raw/clip/geometry/frames';raw.mkdir(parents=True)
    np.savez(raw/'000000.npz',rgb=np.ones((4,4,3)),intrinsics=np.eye(3))
    configs=[]
    for name,z in [('old',1.),('new',2.)]:
        root=tmp_path/name;images=root/'clip/capture/images';images.mkdir(parents=True)
        (root/'registration.json').write_text('{}');(images/'000000.jpg').write_bytes(b'identical RGB')
        np.savez(root/'clip/registered.npz',t=[0.],source_frame=[0],camera_z=[z])
        configs.append(dict(videos=[dict(id='clip',path=str(video))],rigid_motion=dict(
            registration=str(root),inference=str(tmp_path/'raw'),checkpoint=str(checkpoint),
            target_label='can',seed_views=6,detection_threshold=.25,device='cpu')))
    old,new=configs;return old,new,dict(source_sha256=source_files(old))


def test_mask_reuse_checks_consumed_content_after_world_camera_change(inputs):
    old,new,report=inputs;proof=verify_image_observation_reuse(new,old,report)
    assert proof['original_source_manifest_verified']
    assert not proof['world_camera_poses_reused']
    assert len(proof['episodes'])==1


def test_reuse_rejects_modified_rgb_and_sample_timestamps(inputs):
    from pathlib import Path
    old,new,report=inputs;root=Path(new['rigid_motion']['registration'])/'clip'
    image=root/'capture/images/000000.jpg';image.write_bytes(b'different RGB')
    with pytest.raises(ValueError,match='RGB'):verify_image_observation_reuse(new,old,report)
    image.write_bytes(b'identical RGB')
    np.savez(root/'registered.npz',t=[.01],source_frame=[0],camera_z=[2.])
    with pytest.raises(ValueError,match='timestamps'):verify_image_observation_reuse(new,old,report)


def test_reuse_cannot_bypass_modified_original_or_changed_segmentation(inputs):
    from pathlib import Path
    old,new,report=inputs;changed=deepcopy(new);changed['rigid_motion']['seed_views']=8
    with pytest.raises(ValueError,match='configuration'):verify_image_observation_reuse(changed,old,report)
    (Path(old['rigid_motion']['registration'])/'registration.json').write_text('{"changed":true}')
    with pytest.raises(ValueError,match='Original'):verify_image_observation_reuse(new,old,report)
