# Calibrated CPU transfer

Follow the [quick start](../../docs/guide.md#快速开始). Each of the two object types has separate fit and validation captures with different paths. The generator writes calibrated RGB, masks, keypoints, motion events, independent convex parts, and an isolated truth directory. The handled object is a solid rectangular body with an open grip, without a liquid cavity. The synthetic hand is a keypoint occluder with placeholder finger rotations.

A fixed seed controls camera translation and rotation noise and one-pixel mask boundary perturbations. See inputs.json and the requests for the amplitudes. Source masks use independently rasterized parts. The cylinder uses the existing upright fitter and the handled object uses the general mesh fitter. Each capture is inferred independently from its own non-held measurements. No fit is transferred between videos. Three image times in each capture are withheld entirely from estimation and checked by the native assembly renderer. The planning stage checks geometry and timing. The final score loads truth only after both predictions and the G1 delivery exist. It reports all frames, including interpolated times. Rotation uses full SO(3) distance, including unobservable cylinder yaw.

The CLI runs assembly and task trajectory workflows from the estimated calibrated scene. MANO fitting, external surface contact, free grasp and robot feasibility are outside this endpoint. The quick start adds `--small` to generation, uses fewer samples and lower replay resolution and executes a candidate plan in a single run. It requires both native automatic gates, bundle integrity and G1 export. It never issues a visual review or claims acceptance.

## Editable worlds

Run the [CPU quick start](../../docs/guide.md#快速开始) to build both shapes from scratch.
For an existing, complete synthetic bundle produced by this version, use fresh output directories.

```bash
out=runs/public
python -m ego_sim world compose "$out/worlds.json" "$out/worlds"
python -m ego_sim world verify "$out/worlds/handle"
python -m ego_sim world replay "$out/worlds/replay.json" "$out/replay"
```

Open `replay/index.html` under the output directory. Add `--preview` to replay for four stills per episode.
Use `python -m mujoco.viewer --mjcf="$out/worlds/handle/scene.xml"` in a desktop session to inspect the free body.

- `fit.py` writes the ordinary world and view requests. Each view selects the fit and validation recordings of one shape. Only the fit recording contributes color samples. The three held image times are excluded.
- The passive scene starts on the first platform. The initial vertical offset is the difference between the support top and the lowest transformed collision vertex. The simulator settles the body for two seconds before export. Its starting state and the subsequent two-second drift check are independent of the reference playback.
- In the first small run, the initial image fit of the handled object intersected the support by about 24 mm. The free body moved 162 mm. The support correction and settling reduced subsequent drift to 0.019 mm on that run. This leaves the fitted trajectory and its truth errors unchanged. Check `checks.json` and `errors.json` separately.
- The input has one hand. The generated background and hand occluder are absent from the physics model. Black pixels around the two platforms are expected. Full-frame coverage measures visible geometry, including priors.
