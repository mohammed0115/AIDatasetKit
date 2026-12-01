# D-028 Gate notes (pre-merge)

## Gate A — discarded leaf work
Leaf agents wrote uncommitted alternate files on the primary worktree. Those uncommitted edits were discarded via `git reset --hard` / `git clean -fd` after the verified `d028-impl` worktree commit `d207e55` was fast-forwarded into `d028-functional-closure`.
- Worktrees preserved: `AIDatasetKit-d028-impl` (branch `d028-impl` @ `d207e55`), plus historical G3 worktrees.
- No branches deleted.
- Discarded alternate layouts (e.g. `categorical_association.py`, multi-file `segmentation/*`) were superseded by the integrated modules under `association.py` / `segmentation/api.py` / `visualization/exports.py`.
- No pre-existing user working-tree changes were present after the ownership freeze commit `80e1244`.

## Gate B — Scenario E
Explicit acceptance added: `tests/unit/test_d028_business_scenarios.py::test_scenario_e_branch_performance`.
Supporting G7 references remain: `test_g7_w2_relationship_join.py::test_branch_product_isolation`, `test_g7_w3_cross_dataset.py::TestScenarioDMultiTableRevenue::test_no_double_counting_order_items`.

## Gate C — skips (local Windows reference)
48 skips, all expected: parquet/pyarrow optional (6), Windows-minimum platform (1), model capability matrix skips (39), regression-target backend cliff (2). No newly skipped D-028 acceptance tests.

## Gate D — performance
No mandatory SLA/benchmark acceptance for the 32 residual IDs in the authoritative matrix; operation-level timing remains G11. Bounded smoke timings recorded in D028_FINAL_CERTIFICATION_SEAL. Residuals PERF-G3-001 / PERF-G5-001 / PERF-G7-001 preserved.
