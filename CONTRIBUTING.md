# Contributing

Read [AGENTS.md](AGENTS.md) and [the workflow protocol](docs/agent_workflow.md)
before changing reconstruction behavior.

1. Put scene-specific geometry, labels, event times and validation splits in a
   request JSON. Add a reusable operation only when existing operations cannot
   express the method; do not add room-specific pose-fixing scripts.
2. Explain the concrete input failure and resulting behavior in a pull request.
   Preserve raw estimates, coordinate/time conventions and missing-data masks.
3. Do not overwrite frozen runs, source snapshots or accepted evidence. Fork a
   new request and bind review feedback to the actual image and metric hashes.
4. Test the changed contracts. Numerical or contact changes need geometric
   evidence; CLI/docs changes do not require rerunning every neural model.
5. Keep captures, checkpoints, environments, run logs and account configuration
   out of commits. Include only redistributable synthetic fixtures in tests.

## Checks

The small public CI suite needs no GPU, checkpoints or private recordings:

```bash
python -m pip install -e '.[test]'
python -m pytest -q tests/test_repository_contract.py tests/test_end_to_end.py
```

The complete suite additionally needs the geometry/simulation/hand dependencies
described in [installation](docs/installation.md). MANO-specific tests skip when
the licensed asset is absent. Run it in a prepared environment:

```bash
EGO_SIM_TEST_PYTHON=/path/to/prepared/bin/python bash scripts/test.sh
```

For a reconstruction change, attach the scoped request, numeric checks and native
before/after comparisons only when you have permission to share their contents.
An automatic pass and a visual acceptance are separate results. Keep failed
checks visible and describe which claims remain unverified.
