# G3-W3 Data Cleaning Report

```text
WAVE                  = G3-W3
BRANCH                = g3-w3-data-cleaning
STARTING_SHA          = b74ecf91eac802b9354eec49711e43eeda8d079b
G3_W2_CODE_SHA        = 891a828587e8632ce3e1a72d0e1b66f2adb8c507
CANDIDATE_SHA         = a260c3003b33fa9f60da23e381b1edb51eaccb3b
MAIN                  = cc748fa13639c4397029661ddcbd9ad7a1413e2b
BASELINE_ANCESTRY     = PASS (0ebac48 ⊂ 891a828 ⊂ b74ecf9; transform-only executable delta)
CAPABILITIES_PROMOTED = 0
MAIN_MERGED           = NO
REMOTE_PUSHED         = NO
```

## Capability IDs in scope (milestones — not promoted)

| ID | Focus |
|---|---|
| G3-01 | Missing-value handling (`drop_missing`, `fill_missing`) |
| G3-03 | Numeric conversion hygiene (`clean_numeric` + existing `cast_columns`) |
| G3-04 | Date normalisation (`parse_dates` with explicit format) |
| G3-06 | String normalisation (`normalize_text`) |
| G3-07 | Category normalisation (`map_categories`) |
| (invalid values) | `replace_values` sentinel policy |

**Deferred:** G3-05 model scaling; outlier detection/handling; locale numeric parsing; fuzzy category match; G3-W4 agg/pivot; G5 trends.

## Operations implemented

| Op | Strategies / key params |
|---|---|
| `drop_missing` | `how=any\|all` on selected columns |
| `fill_missing` | constant, mean, median, mode, ffill, bfill (+ optional `group_by` for f/b fill) |
| `replace_values` | explicit sentinels → null or constant |
| `normalize_text` | strip, collapse_whitespace, case, empty_to_null, unicode_form |
| `map_categories` | explicit mapping; unknown keep\|null\|raise |
| `clean_numeric` | numeric dtype required; optional `infinite_to_null` |
| `parse_dates` | **required** `format`; on_error raise\|null; utc flag |

## Null semantics

| Token | Default treatment |
|---|---|
| None / NaN / pd.NA / NaT | Missing (`isna`) |
| `""` / whitespace-only | **Not** missing unless `normalize_text(empty_to_null=True)` after strip |
| ±Inf | Numeric values; optional `clean_numeric(infinite_to_null=True)` |

## Numeric / date policies

- No locale/currency guessing; use `cast_columns` for string→number.
- No silent truncate/round to int (existing cast rules).
- Dates require explicit `format`; no day/month guessing.
- Timezone: `utc=True` only when requested; no silent TZ strip beyond pandas/`utc` flag.

## Privacy

`operation_evidence` redacts: fill constants, sentinels, replacements, category mappings (and prior filter/derive literals). Column names and strategy ids retained.

## Reused components

`apply_transform`, `TransformOperation`/`Limits`/`Result`, fingerprints, `cast_columns`/`filter_rows`/`drop_duplicates`, resource limits (`max_mapping_entries` added).

## API example

```python
from aidatasetkit.transform import (
    apply_transform, normalize_text_operation, fill_missing_operation,
    map_categories_operation, parse_dates_operation, replace_values_operation,
)
```

## Tests

| Suite | Result |
|---|---|
| Cleaning + transform units | PASS |
| Architecture (acyclic) | PASS after HandlerOutput extraction |
| Full JUnit | **5056** = **5004** passed + **52** skipped + **0** failed |
| Collect-only | 5054 |

## Performance (tracemalloc during apply_transform)

Env: Windows 11 / Python 3.12.16 / pandas 3.0.5.

| Op | 1k | 100k | 1M |
|---|---|---|---|
| normalize_text | (see run) |  — | 25.5s / 142 MiB |
| fill_missing_mean | — | 0.20s / 9.3 | 2.09s / 68.5 |
| map_categories | — | 0.58s / 16.4 | 13.2s / 153 |
| clean_numeric | — | 0.23s / 9.3 | 7.8s / 75.8 |
| parse_dates | — | 0.67s / 15.1 | 5.6s / 139 |

Evidence JSON remained ~680–770 bytes. Note: 1M text/map paths are Python-row loops — recorded honestly; optimization is future work, not a silent claim of vectorised speed.

## Defects

None open for G3-W3. OBS-001 remains environmental (not re-failed this suite).

## Final gate

**PASS** (local certification candidate).

## G3-W4 preview (not implemented)

- **IDs:** G3-12, G3-13, G3-14
- Group-by, aggregations (count/sum/mean/median/min/max/std), pivot/unpivot
- Deps: G3-W2/W3 ops; evidence metrics; no silent row explosion
- Reuse: `apply_transform`, limits, redaction, HandlerOutput
- Acceptance: immutable inputs; explicit agg specs; fingerprints; empty-group policy

## Footer

Library-code SHA: `a260c3003b33fa9f60da23e381b1edb51eaccb3b`
