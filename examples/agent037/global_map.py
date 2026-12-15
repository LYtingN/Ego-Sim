"""Re-estimate with shared self-calibrated focal length and cross-time feature matches."""

import sys
from pathlib import Path

import numpy as np
import pycolmap as p

from ego_sim.worlds.cli import check_split


def run(root):
    check_split(root)
    folder = root / "global"
    folder.mkdir()
    estimates = [p.Reconstruction(d).cameras[1].params[0] for d in sorted((root / "mapping").glob("[0-9]*"))]
    focal = np.median(estimates)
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
        reader_options=p.ImageReaderOptions(camera_params=f"{focal},384,216"),
        extraction_options=options,
        device=p.Device.cpu,
    )
    p.match_exhaustive(db, matching_options=p.FeatureMatchingOptions(num_threads=4), device=p.Device.cpu)
    o = p.IncrementalPipelineOptions(
        num_threads=4,
        random_seed=7,
        ba_refine_focal_length=False,
        ba_global_frames_ratio=1.25,
        ba_global_max_num_iterations=32,
        ba_local_max_num_iterations=15,
    )
    o.mapper.init_min_num_inliers = 50
    o.mapper.abs_pose_min_num_inliers = 15
    o.mapper.init_min_tri_angle = 7
    o.mapper.abs_pose_max_error = 5
    o.mapper.filter_max_reproj_error = 2
    for i, model in p.incremental_mapping(db, images, folder, options=o).items():
        print(i, model.summary())


if __name__ == "__main__":
    run(Path(sys.argv[1]))
