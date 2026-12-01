# D-028 File Ownership Manifest

```text
DOCUMENT = D028_FILE_OWNERSHIP
STATUS   = ACTIVE FREEZE
INTEGRATION_OWNER = central agent (this session)
EXECUTION_MODE = HYBRID (parallel leaf agents + sequential integration)
BRANCH = d028-functional-closure
BASELINE = 145a1de759074ea5cffacfa66298250169657211
```

## Frozen shared surfaces (integration owner only)

- `aidatasetkit/facade/facade.py`
- `aidatasetkit/__init__.py`
- `aidatasetkit/core/exceptions.py`
- `tests/integration/test_architecture_boundaries.py`
- `tests/integration/test_facade.py` (public surface allowlist)
- `docs/cto/CAPABILITY_MATRIX.csv`
- Audit schema / evidence schema versions
- CI workflows / pyproject / dependency locks

Leaf tracks submit integration notes; do not edit frozen files concurrently.

## Track ownership

| Track | Own packages | Own tests | Own evidence |
|---|---|---|---|
| A | `ingestion/`, `profiling/`, quality modules | `test_ingestion*`, `test_profiler*`, `test_quality*`, `test_date*` | `docs/evidence/D028_TRACK_A_*.md` |
| B | `statistics/`, new `segmentation/` | `test_statistics*`, `test_segmentation*` | `docs/evidence/D028_TRACK_B_*.md` |
| C | `visualization/` | `test_visualization*` | `docs/evidence/D028_TRACK_C_*.md` |
