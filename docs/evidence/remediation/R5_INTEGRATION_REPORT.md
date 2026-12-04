# R5 integration (R5-A, R5-B, R5-C, R6-fix, RV3 fixes)

```text
BRANCH  = r5-candidate
MERGED  = r5a, r5b (earlier), r5c-candidate 581399b, r6-fix d5c0753, RV3-001/002 fixes
FULL SUITE (before the ratchet fix): reference 8313 passed / 45 skipped / 1 failed; minimum 8283 / 52 / 1 failed
FAILURE = test_listed_functions_never_grow: build_analytical_context 246 -> 253 lines (RV3-001 fix inline)
FIX     = redaction moved into _scrub_caller_text_in(); call site one line; ratchet + RV3 + context tests 23/23 on both stacks
STATIC  = mypy ratchet 0 (baseline 0); mypy --python-version 3.12 clean (174 files); ruff clean
REAL    = Stage A 19/19 cases, 154/154 checks on both stacks (R6-fix evidence)
REGISTER= FIXED 120, PARTIALLY_FIXED 2, OPEN 1, DUPLICATE 1; no P0/P1/P2 open (D-065)
CI      = see run recorded below
```
