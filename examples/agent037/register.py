"""CPU structure from motion using only the fit split. Independent of the rendering oracles."""

import sys
from pathlib import Path

import pycolmap as p

from ego_sim.worlds.cli import check_split


def run(root):
    check_split(root)
    folder = root / "mapping"
    folder.mkdir()
    db = folder / "features.db"
    images = root / "fit"
    names = [x.name for x in sorted(images.glob("*.png")) if int(x.stem) % 5 in [0, 2]]
    options = p.FeatureExtractionOptions(num_threads=4)
    options.sift.max_num_features = 1800
    p.extract_features(
        db,
        images,
        image_names=names,
        camera_mode=p.CameraMode.SINGLE,
        camera_model="SIMPLE_PINHOLE",
        reader_options=p.ImageReaderOptions(default_focal_length_factor=0.75),
        extraction_options=options,
        device=p.Device.cpu,
    )
    p.match_sequential(
        db,
        matching_options=p.FeatureMatchingOptions(num_threads=4),
        pairing_options=p.SequentialPairingOptions(overlap=7, quadratic_overlap=True),
        device=p.Device.cpu,
    )
    o = p.IncrementalPipelineOptions(
        num_threads=4,
        random_seed=7,
        ba_global_frames_ratio=1.25,
        ba_global_max_num_iterations=24,
        ba_local_max_num_iterations=12,
    )
    o.mapper.init_min_num_inliers = 50
    o.mapper.abs_pose_min_num_inliers = 18
    o.mapper.init_min_tri_angle = 7
    o.mapper.abs_pose_max_error = 5
    o.mapper.filter_max_reproj_error = 2
    for i, model in p.incremental_mapping(db, images, folder, options=o).items():
        print(i, model.summary())


if __name__ == "__main__":
    run(Path(sys.argv[1]))
