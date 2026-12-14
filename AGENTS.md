# Scene reconstruction work

Use `docs/agent_workflow.md` and the JSON tools in `ego_sim.scene_workflow` for
scene reconstruction. Keep room-specific geometry, labels, time windows and
fit/validation splits in a scene request. Do not add a new room-specific Python
script to adjust a pose or fill a visual hole.

1. Inspect the source images and video contact sheets. Establish which objects
   moved, and keep independent fitting and validation videos.
2. Run `status`, `diagnose` and `next`. Use the allowlisted operation catalog;
   inspect failed logs before an explicit retry. A held filesystem lock means a
   writer is active even when its PID is not visible in this process namespace.
3. For a configuration change, `fork` a request into a fresh run. Frozen inputs,
   source snapshots and accepted evidence are not edited in place. Reuse a
   completed stage only when the harness verifies its dependency hashes.
4. Inspect native comparison images before submitting `review`. Feedback must
   identify the exact image and metrics hashes. Accepting background coverage
   does not certify metric accuracy, complete objects, or grasp dynamics.
5. Limit a single repair investigation to three candidate configurations. If
   evidence is insufficient, record the failure and the specific missing
   viewpoints/measurements instead of repeatedly relaxing acceptance thresholds.
6. Keep observed surfaces separate from completion priors, visual meshes
   separate from collision geometry, and reference playback separate from free
   dynamics. Do not force reference poses during a grasp validation.
7. Use `python -m ego_sim cleanup plan/apply` for generated runs. Retain accepted runs,
   rollback baselines, source evidence and their dependency closure. Original
   photos/videos, checkpoints and environments are outside its deletion scope.

The CLI and JSONL service are tools for the current outer agent. They do not
contain an embedded LLM, expose an MCP server, or start an unattended agent.
No network service is needed for native offscreen validation. Start the viewer
with `scripts/view_mesh_scene.sh` in a terminal that permits localhost sockets.
