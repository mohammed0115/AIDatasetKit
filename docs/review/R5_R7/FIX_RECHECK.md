# Fix re-check — RV8-001 and RV8-002

Reviewer model: Grok 4.7
Date: 2026-12-05
Fix tree: detached `a59cbea` (docs note on top of the code fix `1d627a9`)
Package file: `/home/mohammed/.cache/r8-fix/aidatasetkit/__init__.py`
Stacks: pandas 3.0.5 and pandas 2.1.4
Repro: `docs/review/R5_R7/repro/r8fix_recheck.py`, which runs `probe_equality.py` with its import path pointed at the fix tree, then the extra cases below.

## RV8-001

The original pivot case, values 10 and 3 under labels `1` and `True`, now raises `ValidationError` instead of returning column `1` with sum 13. Same message on both stacks.

| case | pandas 3.0.5 and 2.1.4 |
|---|---|
| columns `1` and `True` | refused |
| columns `0` and `False` | refused |
| index `1` and `True` | refused |
| index `0` and `False` | refused |
| columns `True` and `2` | two columns, sums 10 and 3 |
| columns `1` and `1.0` | one column, sum 13 |
| columns `1` and `numpy.bool_(True)` | refused |

`group_aggregate` still returns separate groups for `1` (sum 14) and `True` (sum 6). The other equality cases in `probe_equality.py` are unchanged.

## RV8-002

`numeric_other/c2_new_candidates.py` is classified FIXED. The note keeps the triage-time description and then says the STILL_DEFECT label was stale, that NEW-R7-001 was fixed in `f9ecb8f`, and that the live behaviour is the fix. Counts: FIXED 62, N/A 17, PROBE_ENV 5, INTENDED_CHANGE 1. No STILL_DEFECT row.

## G3-14

AGREE. The disagreement was the silent pivot merge. That call now refuses the mixed key, so plain CERTIFIED no longer overstates the capability.

FIX_VERDICT: CONFIRMED
