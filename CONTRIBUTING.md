# Contributing

Read [AGENTS.md](AGENTS.md) and [the workflow protocol](docs/agent_workflow.md)
before changing reconstruction behavior.

1. Keep managed scene geometry, labels, events and splits in request JSON.
   For a programmable world, isolate its authoring module under `examples/`
   and document observed inputs and priors separately. Keep room-specific
   coordinates and pose corrections out of shared modules.
2. Explain the concrete input failure and resulting behavior in a pull request.
   Preserve raw estimates, coordinate/time conventions and missing-data masks.
3. Do not overwrite frozen runs, source snapshots or accepted evidence. Fork a
   new request and bind review feedback to the actual image and metric hashes.
4. Verify the changed contracts. Numerical or contact changes need geometric
   evidence; CLI/docs changes do not require rerunning every neural model.
5. Keep captures, checkpoints, environments, run logs and account configuration
   out of commits. Share only evidence you are authorized to distribute.
6. Prefer direct code and shared implementations. Keep comments for non-obvious
   geometry, invariants and provenance; put workflow explanations in docs.

## Checks

Run the checks locally from a clean checkout in a fresh Python 3.11 environment.
The commands below test the unpacked source distribution, including fixtures,
without checkpoints, private recordings or a GPU. Verbose output identifies
optional tests that need a separate runtime.

```bash
work=$(mktemp -d)
python -m pip install build ruff==0.17.6
ruff check ego_sim scripts tests examples/synthetic examples/agent037
ruff format --check ego_sim scripts tests examples/synthetic examples/agent037
python -m build --sdist --outdir "$work/dist"
mkdir "$work/source"
tar -xzf "$work"/dist/ego_sim-*.tar.gz --strip-components=1 -C "$work/source"
diff -r --exclude=__pycache__ tests "$work/source/tests"
cd "$work/source"
python -m pip install -e '.[geometry,captures,robot]'
python -m pip check
python -m compileall -q ego_sim scripts
python -m unittest discover -s tests -p 'test_*.py' -v
ego-sim --help
python -m ego_sim --help
python -m ego_sim plan --help
python -m ego_sim demo --help
python -m ego_sim retarget --help
python -m ego_sim workflow catalog
python -m ego_sim workflow catalog --pipeline surface_contact
python -m ego_sim workflow catalog --pipeline assembly
```

For a CPU test of both editable worlds, follow the [synthetic quick start](docs/guide.md#快速开始)
in a separate simulation environment.

For geometry/simulation changes, use a prepared environment as described in
[installation](docs/installation.md). Verify an existing bundle without editing
its files, and compare native renders before and after the change:

```bash
python -m ego_sim demo status /path/to/demo
```

For a reconstruction change, attach the scoped request, numeric checks and native
before/after comparisons only when you have permission to share their contents.
An automatic pass and a visual acceptance are separate results. Keep failed
checks visible and describe which claims remain unverified.

## Extending the project

**Workflow operations.** Declare dependencies and runtime in `workflow/catalog.py`.
Validate requests in `requests.py` and bind input files in `sources.py`. Use fixed
argument lists in `commands.py`. Write to a fresh operation directory, retain
failure logs and use the existing diagnostics and review checks. Test missing
inputs, stale hashes, compatibility with frozen catalogs and a fresh fork.

**Asset types.** Start with a `compound` or `mesh`. For a new procedural shape,
update `geometry/parametric.py` and `geometry/assets.py`. Specify metres and kg,
record observed and inferred parts, and keep visuals separate from numbered
convex colliders. Validate with `mesh_summary`, test placement and rejection of
unsupported requests, and update the [support matrix](docs/codebase_architecture.md#物体支持矩阵).
