"""Re-localize the sections with abrupt jumps found in the first global fit."""

import sys
from pathlib import Path

import pycolmap as p

from ego_sim.worlds.cli import check_split


def run(root):
    check_split(root)
    m = p.Reconstruction(root / "global/0")
    for im in list(m.images.values()):
        n = int(im.name[:-4])
        if n < 30 or n in (150, 405, 557):
            m.deregister_frame(im.frame_id)
    stage = root / "reseed"
    stage.mkdir()
    m.write(stage)
    out = root / "refined"
    out.mkdir()
    o = p.IncrementalPipelineOptions(
        num_threads=4,
        random_seed=7,
        ba_refine_focal_length=False,
        ba_global_frames_ratio=1.25,
        ba_global_max_num_iterations=32,
        ba_local_max_num_iterations=15,
    )
    o.mapper.abs_pose_min_num_inliers = 15
    o.mapper.abs_pose_max_error = 5
    o.mapper.filter_max_reproj_error = 2
    for i, model in p.incremental_mapping(
        root / "global/features.db", root / "fit", out, input_path=stage, options=o
    ).items():
        print(i, model.summary())


if __name__ == "__main__":
    run(Path(sys.argv[1]))
