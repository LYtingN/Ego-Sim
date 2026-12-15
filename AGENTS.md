# Agent-directed real-to-sim work

The outer coding agent owns the reconstruction strategy. It can inspect source
views, choose or implement algorithms, write scene-specific executable worlds,
compose existing tools, render, diagnose errors, and iterate. It may delegate
independent roles when authorized by the user. No embedded agent or network
service is required. Use the existing CLI workflows when they help. Their
allowlist governs that runner, not the choice of authoring method.

## Evidence and evaluation

- Declare the source modality, permitted evidence, output, budgets, and scoring
  protocol before fitting. Inspect authorized fit images and contact sheets.
  Use independent recordings for validation. A split within one recording can
  diagnose a candidate but cannot certify generalization. Record missing views.
- Keep original sources, acceptance tests, frozen baselines, accepted feedback
  and evidence immutable. Use a fresh run for every changed configuration.
  Reuse results only with verified dependencies. Respect active filesystem locks.
  For the managed runner, follow docs/agent_workflow.md, inspect status,
  diagnose, next and logs, and fork before changing a request.
- Author scene programs in an isolated directory. Record source hashes, model
  versions, scale assumptions and per-component evidence. Keep observed data
  separate from fitted or inferred solids and material or dynamics priors.
  Never turn unobserved surfaces into claimed measurements.
- Keep reference assets, calibration and depth out of an RGB-only build.
  Keep scoring separate. Never tune geometry to withheld labels. Verify
  native rendered comparisons and report coverage, incorrect surfaces, unknowns,
  missing poses and failure examples. Bind reviews to exact image and metrics hashes.
- Separate visuals from collision geometry and scripted playback from free
  dynamics. Do not force poses in grasp tests. A complete-looking render cannot
  certify scale, contact, policy success or training readiness.
- Iterate within the user-authorized resource budget. Log negative results,
  stop on evidence or resource limits, and name the missing measurements.
  Do not relax a gate to obtain a pass. Promote new reusable tools only after
  tests. Keep private footage, checkpoints and generated runs out of git.
- Use python -m ego_sim cleanup plan/apply for managed runs. Preserve accepted
  artifacts and their dependency closure. Never discard originals, environments
  or external inputs. Keep local experiments off remotes unless instructed.
