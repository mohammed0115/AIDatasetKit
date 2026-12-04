# Independent review of AIDatasetKit R4

**Model:** Grok 4.7
**Date:** 2026-12-04
**Repository:** `/home/mohammed/AIDatasetKit-r4review`, branch `review/r4-independent`
**Baseline:** `a156ea4` in `/home/mohammed/AIDatasetKit-r4base`
**Candidate code:** `4a54a02` (docs HEAD `0fe473f`; the brief's `7fdb45f` is a later docs commit, not the code baseline)
**Stacks:** Python 3.12.14 / pandas 3.0.5 / numpy 2.5.2, and Python 3.11.17 / pandas 2.1.4 / numpy 1.26.4

## Scope

Covered: all 16 claims, with an oracle outside the repository tests (numpy `corrcoef`, `inspect`, `csv`, `sqlite3.getconfig`, a fresh artifact rebuild and hash). Both stacks for the behaviour claims. Hunt for `str(label)` collisions, facade signatures, HTML escaping, and the finding register.

Not covered: the full test suite; a finished mypy process (the run exited 120 under a 2 GB virtual-memory cap and wrote no error list); `ModelTrainer.train` as its own session; a full recomputation of `ALLOWED_DEPENDENCIES`; the function-length ratchet.

No file under `aidatasetkit/`, `tests/`, `docs/audit/`, or `docs/cto/` was modified. Nothing was pushed, merged, tagged, or published.

## Verdict counts

| Verdict | Count |
|---|---|
| VERIFIED | 13 |
| PARTIAL | 3 |
| REFUTED | 0 |
| REGRESSION | 0 |
| UNVERIFIABLE | 0 |

PARTIAL claims: R4-001 (live mypy not reproduced), R4-008 (full import graph not recomputed), R4-009 (ratchet and split-function outputs not re-executed). The groupby sites already passed `observed=True` on the baseline, so that pin is not a hidden result change.

## Findings

| Id | Severity | What happens |
|---|---|---|
| RV4-001 | P1 | `AIDataFacade.statistics()` stores numeric columns under `str(name)`. Columns `0` and `"0"` both profile as numeric. The returned dict has one key, `"0"`, with mean 20. The integer column's mean 2 is gone, with no warning. Both stacks. Same result on the baseline. |
| RV4-002 | P1 | `TargetProfile.to_dict` and `AuditBuilder._target_evidence` key class counts by `str(label)`. `{0: 4, "0": 7}` is published as `{"0": 7}`. The count 4 is dropped. Both stacks. Same on the baseline. |
| RV4-003 | P2 | `ChartPreparer._category_counts` does `astype(str)` before `value_counts`. Values `0, "0", 0, "0", 1` become labels `['0', '1']` with counts `[4, 1]`. Both stacks. Same on the baseline. |

These three are the holes left beside the collisions R4 did fix. They are not regressions. They are silent merges on a path the wave touched (`facade.py`, `core/types.py`, `visualization/preparation.py`) and did not close. None of them fires on ordinary string column names. `release_blocking` is false for that reason.

Repros: `docs/review/R4/repro/rv4_001_facade_statistics.py`, `rv4_002_class_counts.py`, `rv4_003_chart_categories.py`.

## What the wave actually changed

The claimed fixes hold, on both stacks, against the baseline:

- Default `multivariate_summary` on columns `0` and `"0"`: baseline correlation matrix is all 1.0; candidate matches numpy (−1) and warns `column_labels_share_text_form`. A repeated real label is now `SchemaError`. `assign_rule_segments` uses the real label. A frame with columns `1` and `True` is refused (`1 == True`); the baseline reported correlation 1.0.
- `FrequencyTable.to_dict` refuses `1`/`"1"`, `0`/`"0"`, and `True`/`"True"`. The baseline kept one count and dropped the other.
- Canonical JSON and `scrub_evidence` refuse `{1: "a", "1": "b"}`. The baseline kept `"b"`.
- Text lengths ignore `bytes` and non-strings. A mixed column's mean moves from 2.25 (baseline, empty bytes counted) to 3.0. Arabic, emoji, and a combining mark stay at mean 1.666.
- An unclosed quote under auto-detection names the quoting and the line. The baseline said "between 2 and 2 fields". Ragged rows still get the field-count message.
- `report.html` shows C0, DEL, and bidi overrides as `\xNN` / `\uNNNN`, keeps Arabic and LRM, and escapes `<script>`. The artifact JSON of those characters is identical to the baseline.
- SQLite on Python 3.12: defensive on, trusted schema off, load extension off, `query_only` on. Python 3.11 skips `setconfig` and says so in `docs/limitations.md`.
- Forest predictions, datetime epoch integers (s/ms/us/ns, naive and UTC, including NaT), k-means labels, and a tz-aware trend with one NaN match the baseline on both stacks. The two forest strategies now share one frozen `ModelCapabilities` object. That sharing does not change predictions.
- Semantic goldens rebuild byte-identical. Fingerprints `1106373f…` (pandas 3) and `43e4d071…` (pandas 2). The illustrative `audit.json` / `report.html` differ from the committed copies only because this machine's Python is 3.12.14 and the committed provenance says 3.12.16.
- Facade: 42 delegate signatures match their targets in name, kind, and default. The only annotation gap is `refuse_postgresql`'s `*args/**kwargs` (`Any` on the facade, unannotated on the target). An invalid call now raises `TypeError` at the facade; the baseline raised `SchemaError` after the frame check. That is the changelog's exception.
- `transform` and `trends` do not import `evidence`. `evidence.fingerprint` is the same module object as `core.fingerprint`, and importing the old path still loads `evidence` (the disclosed residual).
- The finding register has 104 rows: FIXED 95, PARTIALLY_FIXED 3, OPEN 5, DUPLICATE 1. The eight not-closed rows are all P3. The partial rows say what was left for R5 and R6. D-058 is the acting CTO accepting a wave Claude integrated. It is not an independent review.

## Test quality

The new collision tests lock the functions that were edited (`multivariate_summary`, `assign_rule_segments`, `FrequencyTable.to_dict`). They do not walk the other `str(label)` dictionaries in the same packages. That is why RV4-001, RV4-002, and RV4-003 survived a wave whose changelog says this pattern was fixed. The golden check is real for the semantic fixture; comparing the illustrative `audit.json` byte-for-byte fails on any machine whose Python patch version differs, which the example script already warns about.

## Governance

The status counts match the register. The three PARTIALLY_FIXED rows are scoped: inf handling stays divergent until R5; groupby sites are pinned rather than merged; nineteen long functions remain under a shrink-only ratchet. Treating D-058 as an independent acceptance would be wrong. The numbers themselves are not inflated relative to the file.

REVIEW_VERDICT: ACCEPT_WITH_FINDINGS
