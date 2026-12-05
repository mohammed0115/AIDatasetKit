# Independent Review (R8) of AIDatasetKit R5, R6-fix and R7

**Reviewer:** a model family other than the one that implemented R5–R7 (state the exact model). The implementing agent wrote, integrated and accepted R5–R7 (D-062..D-067); that acceptance is not independent.

## Under review
| | |
|---|---|
| Repo | `/home/mohammed/AIDatasetKit-r8b`, branch `review/r5r7-independent` |
| Baseline (before R5) | R4 tip `2be382c`. Read-only tree: `git worktree add --detach ~/AIDatasetKit-r5base 2be382c` |
| Candidate | `b739acb` |
| Runtime diff | `git diff 2be382c b739acb -- aidatasetkit` |

Read: `docs/evidence/remediation/` R5_A/R5_B/R5_C reports, `R6_FIX_REPORT.md`, `R5_INTEGRATION_REPORT.md`, `R7_RECERTIFICATION_REPORT.md`, `R7/PROBE_TRIAGE.csv`; CHANGELOG; `docs/limitations.md`; DECISION_LOG D-059..D-067; `docs/cto/OPEN_FINDINGS_REGISTER.csv`, `CERTIFICATION_STATUS_REGISTER.csv`.

## Priorities (independent oracles only: stdlib csv/sqlite3/codecs, numpy, plain pandas, hand counts)
1. **Ingestion value policy (R6-fix, D-065)** — the highest-risk default change. Leading-zero codes kept as text; only empty cells missing (`NA`, `None`, `null` stay text); `na_values=`/`text_columns=`; SQLite typing; cp1252/cp1256 detection; blank headers; `header=False` names. Hunt: codes that still lose identity (`+01`, ` 01`, `0x1F`, `1e5`, `٠١` Arabic-Indic digits, thousands separators, quoted fields, BOM, CRLF, TSV, chunked profiling vs `load_table` fingerprint), false positives turning real amounts into text, encoding misdetection on short or mixed files.
2. **Equality policy (R5-B/R5-C, D-064)** — `1`/`True`/`1.0`/`"1"`/`Decimal`/numpy scalars across FrequencyTable, TaskDetector, group_aggregate, pivot (known residual), segmentation, compare_datasets. Silent merge = finding.
3. **R7 triage** — re-run `python scripts/r7_rerun_audit_probes.py` yourself; check each `PROBE_TRIAGE.csv` row, especially every N/A, PROBE_ENV and INTENDED_CHANGE; and NEW-R7-001 (rolling with ±inf/text) and NEW-R7-002 (float CSV performance: time a 600k-row float CSV, baseline vs candidate).
4. **Re-certification** — is each of the 38 re-certified capabilities justified? 14 rest on synthetic evidence only (listed in the R7 report). Is G11-20's upgrade (D-067) justified?
5. **Dependencies (R5-A)** — floors (pyarrow 17, lightgbm 4.6, openpyxl/xlrd), Excel-bomb guard, hash locks.
6. **RV3 fixes** — `tests/unit/test_r3rev_fixes.py`: caller warnings/limitations redaction; issued-digest registry (try to re-verify an edited payload any other way).

## Do not
Modify `aidatasetkit/`, `tests/`, `docs/audit/`, `docs/cto/`. Write only under `docs/review/R5_R7/`; commit only to this branch; no push/merge/tag/publish. Synthetic data only, no downloads. RAM 7 GB shared: one probe at a time, memory-capped; never the full suite (CI runs it).

## Environment
`PY=~/.venvs/aidk-r1/bin/python` (py3.12, pandas 3), `PYMIN=~/.cache/aidk-r1c-min/bin/python` (py3.11, pandas 2.1.4). Always `PYTHONPATH=<tree>` and print `aidatasetkit.__file__`; run baseline checks with `python -P`.

## Deliverables (`docs/review/R5_R7/`)
`CLAIMS_VERIFIED.md`, `REVIEWER_FINDINGS.csv` (ids RV8-001…; P0 data corruption/security/privacy on defaults; P1 wrong result labelled valid or silent data loss; P2 wrong result non-default/misleading status; P3 minor/doc), `repro/` one script per finding (<60 s), `INDEPENDENT_REVIEW_REPORT.md` ending `REVIEW_VERDICT: ACCEPT | ACCEPT_WITH_FINDINGS | REJECT`.
