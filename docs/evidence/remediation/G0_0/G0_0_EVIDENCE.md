# G0-0 evidence reconciliation (CTO-039 §12)

## Exact criterion

`docs/evidence/G0_FINAL_CERTIFICATION_REPORT.md:212` (the G0 seal), row G0-0 "تثبيت Pre-state وBaseline":
evidence `G0_PRE_EXECUTION_REPORT.md` and `G0_BASELINE_CORRECTION_REPORT.md`; acceptance
**"hash الـWIP أُعيد إنتاجه بايتًا ببايت"** (the WIP diff hash is reproduced byte for byte); result PASS; commits `173f3fc`, `0afd53f`.
The audit matrix (`docs/audit/independent/CAPABILITY_IMPACT_MATRIX.csv:2`) states the generic criterion as
"G0 report row PASS with named evidence" and rated it INSUFFICIENT_EVIDENCE because the hash was taken on the
owner's Windows machine (`D:\` working tree) and was "documentary evidence only, not reproducible here".

## Historical reference

`docs/evidence/G0_PRE_EXECUTION_REPORT.md` §1 (captured 2026-09-27, before any change):

| Field | Recorded value |
|---|---|
| PRE_HEAD | `59bb28639b01982e3a1fa882317e1054acb14bea` |
| GIT_DIFF_STAT | `8 files changed, 216 insertions(+), 7 deletions(-)` |
| sha256(git diff) | `e190292e71831a196fcd5bdba974a1766be2fde6b3250c4cd793c285bfe41461` |
| MODIFIED_FILES | CHANGELOG.md, core/config.py, evidence/builder.py, profiling/checks.py, profiling/context.py, tests/unit/test_config.py, test_evidence_artifact.py, test_quality.py |

## Reproduction (from git objects only, Linux, no access to the original machine)

Script: `reproduce_g0_0_wip_hash.sh` (method in its header: the WIP was committed verbatim as `0afd53f` on top of
`3700cad`; the `3700cad..0afd53f` patch is applied to the `59bb286` index in a throwaway index file; the diff is taken with `core.abbrev=7`).
Output on 2026-12-04 (`reproduce_g0_0_wip_hash.cto039.out`; first run in `reproduce_g0_0_wip_hash.out`):

```
wip_tree      = 07af17b5b099caf130614419ddb38a288f58d20b
diff_stat     =  8 files changed, 216 insertions(+), 7 deletions(-)
sha256_actual = e190292e71831a196fcd5bdba974a1766be2fde6b3250c4cd793c285bfe41461
sha256_record = e190292e71831a196fcd5bdba974a1766be2fde6b3250c4cd793c285bfe41461
RESULT = MATCH
```

The reconstructed tree changes exactly the eight recorded files (`git diff --name-only 59bb286 07af17b`).

## Conclusion

- The G0-0 acceptance criterion, as written in the G0 seal, is **met and now independently reproducible**:
  the recorded diff hash, diff stat and file list are reproduced byte for byte from the public repository's git objects.
- What this does **not** prove: that the owner's working tree held nothing else (untracked files are outside `git diff`
  by design and were listed separately), or anything about runtime behaviour. G0-0 has no runtime impact.
- The audit's reason for INSUFFICIENT_EVIDENCE ("not reproducible here") no longer holds.
- **Recommendation to the CTO:** accept G0-0 on this evidence (ceiling 194/232). Per CTO-039 §12 the certification is
  **not** restored automatically; the register keeps G0-0 = INSUFFICIENT_EVIDENCE until the CTO rules.
