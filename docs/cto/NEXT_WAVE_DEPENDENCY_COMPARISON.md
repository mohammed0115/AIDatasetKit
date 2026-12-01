# Next-Wave Dependency Comparison (CTO-013)

```text
DOCUMENT = NEXT_WAVE_DEPENDENCY_COMPARISON
AFTER    = G3 FINAL CERTIFICATION @ main 7140c59
STATUS   = RECOMMENDATION ONLY — neither wave started
```

## Master sequence (Product Owner)

G7-W1 → **G3** → **G5** → **G7 Closure** → G1/G2/G4/G6/G8 → G9 → G10 → G11 → G12 → Release

Engineering often prefers G7-W2/W3 immediately after the new join foundation. This note compares options **without changing the master sequence by silent execution**.

## Capability IDs

### Remaining G5 (exact matrix IDs)

| ID | CurrentStatus |
|---|---|
| G5-01 … G5-10 | MISSING |
| G5-11 | PARTIAL |
| G5-12 … G5-15 | MISSING |

**15 remaining G5 rows.** Deps on certified G3 aggregations/reshape. Do not start without GO.

### Remaining G7 after W1

| ID | Theme |
|---|---|
Exact remaining (not VERIFIED_COMPLETE): **G7-01, G7-03, G7-04 (PARTIAL), G7-08, G7-09, G7-10, G7-12 (PARTIAL)** — 7 IDs.

Already certified (do not re-count): G7-02, G7-05, G7-06, G7-07, G7-11, G7-13.

## OPTION A — G3 → G5 → G7-W2/W3 (master sequence)

| Factor | Assessment |
|---|---|
| Code deps | G5 can consume certified `group_aggregate` / reshape now |
| Reuse | G3 primitives ready; G7 can wait |
| Duplicate risk | Lower for analytics; G7 must still reuse `apply_join` not fork |
| Integration risk | Medium — G5 evidence may touch audit before G7 multi-dataset |
| Critical path | Honors PO sequence; delays relationship features |
| Parallel | G1-R / G2-R possible later |

## OPTION B — G3 → G7-W2/W3 → G5

| Factor | Assessment |
|---|---|
| Code deps | Immediate reuse of `apply_join` + SchemaContract for PK/FK/cardinality |
| Reuse | Maximizes shared join engine before second consumer |
| Duplicate risk | **Lower** for joins — closes the window where G5/G7 invent parallel join logic |
| Integration risk | Medium-high — multi-dataset evidence + schema carefully with 1.6 |
| Critical path | Diverges from PO published order unless PO re-authorizes |
| Parallel | G5 planning docs can proceed offline |

## Recommendation

**Prefer OPTION A (master sequence)** unless PO explicitly re-prioritizes relationships for a named product blocker.

**Engineering hedge:** If OPTION A is kept, issue a hard rule for G5: **must call `aidatasetkit.transform.apply_join`** — no second join engine. That preserves OPTION B’s anti-duplication benefit without reordering waves.

**If PO authorizes sequence change** for Masari multi-table needs, OPTION B is the lower duplicate-implementation risk path.

## Decision required

PO+CTO: confirm next wave = **G5-W1** (Option A) or **G7-W2** (Option B). Neither started under CTO-013.
