# Add an operation or an asset

## A workflow operation

1. Choose a pipeline and its scoped claim. In `ego_sim/workflow/catalog.py`, declare the operation name, dependencies, runtime, settings and purpose. Keep the final review last. Check `catalog_for` for compatibility with previously frozen catalogs.
2. Validate the request in `workflow/requests.py`. Resolve paths relative to the request. Bind every file that can affect the result in `workflow/sources.py`. Keep scene dimensions, episode labels, time windows and splits in the request.
3. Implement a module that writes only to its new operation directory. In `workflow/commands.py`, return a fixed argument list using the declared runtime and verified dependency outputs. Never accept arbitrary commands. Keep legacy snapshots executable. Add a runtime probe and model requirements if the operation introduces dependencies.
4. Define failure evidence in `workflow/diagnostics.py`. A failed operation must retain its log. Use the existing stage review and hash checks in `workflow/reviews.py`. Inspect the native image before submitting feedback. A diagnostic result cannot certify a release.
5. Test initialization, missing inputs, stale dependency hashes, the happy path, and failure without mutations. Exercise `workflow catalog --pipeline NAME`, `status`, `diagnose`, `next` and a fresh fork. Keep imports through `ego_sim.scene_workflow` working for existing callers.

## An asset type

1. First try an existing `compound` or `mesh` asset. The synthetic example shows a handled shape whose opening is preserved by multiple convex colliders. Put physical dimensions in metres, mass in kg and evidence in the asset request.
2. For a new procedural kind, add declaration checks in `geometry/parametric.py` and parts in `geometry/assets.py`. Supply a visual surface with texture or color, and numbered convex collision components. Record whether the geometry is observed or a completion prior. Validate the produced archive with `mesh_summary`.
3. Check placement, axis conventions, masks and motion semantics in `geometry/assembly.py`. Reject unsupported combinations at workflow initialization. Preserve raw motion and source cameras. Add native render comparisons and a test for failure on incompatible geometry.
4. Run `ruff check ego_sim scripts tests examples/synthetic`, the unit suite and the [synthetic transfer](../examples/synthetic/README.md). Document supported stages and unverified physical behavior in the README matrix.
