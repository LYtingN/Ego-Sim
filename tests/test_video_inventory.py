from fractions import Fraction
import json

import av
import numpy as np
import pytest

from ego_sim.video_inventory import inventory, pixel_transform, sample
from ego_sim.scene_diagnostics import sha256


@pytest.mark.parametrize('turns', range(4))
def test_display_rotation_maps_raw_pixels_to_decoded_orientation(turns):
    source = np.arange(12).reshape(3, 4)
    rotated = np.rot90(source, turns)
    matrix = pixel_transform(4, 3, turns, rotated.shape[1], rotated.shape[0])
    for y, x in np.ndindex(source.shape):
        u, v, _ = np.rint(matrix @ [x, y, 1]).astype(int)
        assert rotated[v, u] == source[y, x]


def test_variable_timestamps_and_input_hash_are_preserved(tmp_path):
    path = tmp_path / 'vfr.mkv'
    stamps = [0, 40, 100, 200, 280, 400]
    with av.open(str(path), 'w') as writer:
        stream = writer.add_stream('ffv1', rate=25)
        stream.width, stream.height, stream.pix_fmt = 96, 64, 'yuv420p'
        stream.time_base = Fraction(1, 1000)
        stream.codec_context.time_base = Fraction(1, 1000)
        for i, pts in enumerate(stamps):
            frame = av.VideoFrame.from_ndarray(np.full((64, 96, 3), i * 30, np.uint8), format='rgb24')
            frame.pts, frame.time_base = pts, Fraction(1, 1000)
            for packet in stream.encode(frame):
                writer.mux(packet)
        for packet in stream.encode():
            writer.mux(packet)
    before = sha256(path)
    result = sample(path, tmp_path / 'samples', count=4, max_size=96)
    assert sha256(path) == before == result['video_sha256']
    assert result['decoded_frames'] == len(stamps)
    for row in result['rows']:
        assert row['time_s'] == pytest.approx(stamps[row['source_frame']] / 1000)
    assert result['frame_interval_max_s'] > result['frame_interval_min_s'] * 2
    assert result['world_registration_verified'] is False
    assert json.loads((tmp_path / 'samples/sampling.json').read_text())['selected_for_fusion'] is False


def test_inventory_refuses_output_inside_sources(tmp_path):
    with pytest.raises(ValueError, match='separate'):
        inventory(tmp_path, tmp_path / 'output')
