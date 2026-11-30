# G3-W4 Aggregation & Reshape Report

```text
WAVE                  = G3-W4
BRANCH                = g3-w4-aggregate-reshape
STARTING_SHA          = 203cb84b3a0da96381b1f24f38e6fc305a38ab65 (G3-W3 tip)
CANDIDATE_SHA         = a1a4a8040e3e516b19eeed21bcf6bcd3ce3b2e82
MAIN_CERTIFIED        = ad19cf8c95974d0f80f70b62fa006acf66488338
G7_CI_VERIFIED        = 2c39c7ec4df46a53b1e405a2fa22af871550fdbb
CAPABILITIES_PROMOTED = 0
MAIN_MERGED           = NO
REMOTE_PUSHED         = NO
```

## Capability IDs in scope (milestones — not promoted)

| ID | Focus |
|---|---|
| G3-12 | Group-by (`group_aggregate` keys) |
| G3-13 | Aggregation (count/sum/mean/median/min/max/std) |
| G3-14 | Pivot / unpivot reshape |

## Operations

| Op | Key parameters | Notes |
|---|---|---|
| `group_aggregate` | `group_by`, `aggregations[{column,fn,name}]`, `missing_groups`, `empty_groups=omit` | Observed groups only |
| `pivot` | `index`, `columns`, `values`, `aggfunc`, `missing_groups` | Projected row/col/cell limits enforced |
| `unpivot` | `id_vars`, `value_vars`, `var_name`, `value_name` | Melt; projected size checked |

## Privacy

- Default evidence keeps caller-declared column names and agg fn ids.
- Pivot **generated labels** (data-derived) are redacted in `operation_evidence` (`generated_labels.redacted`).
- Fill/map/filter literals remain redacted as in G3-W3.
- No audit artifact schema change (still 1.6 on certified main; G3 transform evidence is separate `TransformResult.to_dict`).

## Limits

Reuse `TransformLimits.max_rows|max_columns|max_cells` for **projected** and actual output size on reshape ops. Refuses with `TransformResourceLimitError` before silent explosion.

## Performance (local probe)

Env: Windows 11 / Python 3.12.16 / pandas 3.0.5 / tracemalloc during `apply_transform`.

| Op | n | Duration | Peak MiB |
|---|---|---|---|
| group_aggregate | 1k | 0.013 s | 0.1 |
| group_aggregate | 100k | 0.019 s | 5.1 |
| pivot | 1k | 0.021 s | 0.2 |
| pivot | 100k | 0.034 s | 7.4 |
| unpivot (5 value cols) | 1k → 5k | 0.012 s | 0.4 |
| unpivot (5 value cols) | 100k → 500k | 0.072 s | 38.2 |

## PERF-G3-001 carry-forward (from G3-W3)

`normalize_text` / `map_categories` 1M row-loop costs remain documented residuals. Not in G3-W4 acceptance; assign optimization to G3 closure (W5) only if criteria require — do not weaken Unicode/privacy for speed.

## Deferred (not this wave)

- G3-05 model/feature scaling as a general table op
- Outlier detection/handling
- G3-11 joins/merges
- Facade / CLI / audit schema wiring
- Capability promotion

## Final gate (local)

**PASS** (local candidate). Full suite: **5069** = **5017** passed + **52** skipped + **0** failed.

## Footer

Library-code SHA: `a1a4a8040e3e516b19eeed21bcf6bcd3ce3b2e82`
