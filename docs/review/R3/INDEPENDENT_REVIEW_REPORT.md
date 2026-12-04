# Independent review of AIDatasetKit R3

**Model:** Grok 4.7
**Date:** 2026-12-04
**Repository:** `/home/mohammed/AIDatasetKit-r8review`, branch `review/r3-independent` (HEAD `62a6986` when the review started)
**Baseline:** `8741f0b` in `/home/mohammed/AIDatasetKit-r3base`
**Candidate code:** `a833bb8` (identical `aidatasetkit/` to this HEAD). Docs through D-056. CI cited by the brief: run 47342846985.
**Stacks:** Python 3.12.14 / pandas 3.0.5, and Python 3.11.17 / pandas 2.1.4 for the numerical and fingerprint checks.

## Scope

Covered: all 27 claims, with oracles outside the repository tests (`math.fsum`, `pandas.merge`, `numpy.mean`, `inspect` of behaviour, a real `python -m aidatasetkit.cli` subprocess, `os.mkfifo`). Baseline versus candidate for the behaviour changes.

Not covered: a Windows machine (R3-026); a FIFO or symlink race against a concurrent writer; every one of the 163 former `raise ValueError` sites; the AI-004 drop-then-restore path with a section that fits after a larger one is omitted; `allow_inf=True` on `StatisticsEngine.sum`. The full test suite was not run.

No file under `aidatasetkit/`, `tests/`, `docs/audit/`, or `docs/cto/` was modified. Nothing was pushed, merged, tagged, or published.

## Verdict counts

| Verdict | Count |
|---|---|
| VERIFIED | 21 |
| PARTIAL | 5 |
| REFUTED | 1 |
| REGRESSION | 0 |
| UNVERIFIABLE | 0 |

PARTIAL: R3-005 (a missing keyword is still Python's `TypeError`; the 163 sites were not re-audited; a wrong-kind call does raise `ValidationTypeError`), R3-006 (`limit_value` / `__cause__` not exercised; pickle of the new fields works), R3-014 (the restore-when-it-fits path was not executed), R3-021 (ordinary copies and JSON are candidate; a digest rewrite is not), R3-026 (Linux load and the split stat comparison are in the code; Windows was not run).

REFUTED: R3-027. This tree's register is FIXED 83, PARTIALLY_FIXED 2, OPEN 11, DUPLICATE 1. `AI-005` is still PARTIALLY_FIXED. `G0-0` is still `INSUFFICIENT_EVIDENCE`. `DECISION_LOG.md` ends at D-056. There is no D-057 and no certification of 194/232 in these files.

## Findings

| Id | Severity | What happens |
|---|---|---|
| RV3-001 | P2 | `build_analytical_context(warnings=...)` stores the strings as given. `call 12345678901` is still in `context.warnings`. The same digits inside evidence text are redacted, and a safe mean stays. On the baseline the evidence text leaked as well. |
| RV3-002 | P2 | A plain edit of an issued `RelationshipEvidence` becomes `candidate_relationship`. Setting `_issued_digest` to the digest of the edited payload makes `derive_relationship_kind` return `verified_relationship` with `projected_join_rows` 999, which `validate_relationship` did not produce. `limitations.md` says an edited payload is a candidate, and that same-process `object.__setattr__` can defeat the check. The digest rewrite is that second case, and it does not need `object.__setattr__`. `object.__setattr__` on a frozen report also leaves it verified (disclosed). `to_dict`, JSON, `copy.copy`, a hand-built dict, and a subclass are candidate. |
| RV3-003 | P3 | The worksheet's register totals and D-057 are not the state of this branch. See the counts above. |

`release_blocking` is false for all three. RV3-001 and RV3-002 need a caller who already controls the context or an issued payload in this process. They are not a default-data leak of an inferred column: an 11-digit value in an inferred `revenue` column is withheld, and the small measure 12.5 is kept.

## What R3 changed, and what held

- CLI `transform` on a two-row CSV: exit 0, `note` dropped, lineage written. A truncated recipe exits 1 and leaves no output file. The baseline failure mode was "requires a DataFrame".
- Formula prefixes `= + @` tab and full-width `＝` are apostrophe-prefixed. The number -2.5 and the numeric-looking string `-1` are left alone. A leading space (` =1+1`) is also left alone; that case is outside the prefix list the changelog names.
- Terminal filter: ESC and U+202E become visible escapes; Arabic and LRM stay.
- `visualization` exports 34 names and does not import matplotlib. `from aidatasetkit.core import *` resolves. `RECORDED_OPERATIONS` is the seven named methods.
- `ValidationError` is a `ValueError`. `ValidationTypeError` is a `TypeError`. `compare_segments(..., segment_column=["s"])` raises `ValidationTypeError`. The baseline raised `TypeError: unhashable type: 'list'`.
- `StatisticsEngine.sum([1e16, 1, -1e16])` is 1.0, matching `math.fsum`, on both stacks. The baseline returned 0.0. A default NaN still raises `MissingValueError`.
- `FileSizeLimitError` pickles on the candidate and did not on the baseline.
- Publication: a symlink `runs/` writes nothing outside; a symlinked or FIFO `CURRENT` is refused; the name `audit.json\n` is refused.
- The offline scanner flags `from pickle import loads as L`. A scan of the package returned no hits.
- A budget below 1024 raises `ValidationError` and names the floor. A budget of 1200 is accepted by `ContextLimits` and refused at build, stating that 1918 bytes is the smallest context those inputs allow. Keeping the 1024 floor and refusing at build is a coherent partial fix. This tree still records `AI-005` as PARTIALLY_FIXED. Closing it by a D-057 that is not in the log would not match the files.
- Empty-side `projected_join_rows` matches `pandas.merge` for inner, left, right, and outer (0, 2, 0, 2). One empty side plus null keys under `null_keys="error"` is `invalid` / `null_keys_present`.
- Segment means 2.0 and 12.0 match `numpy.mean`. `values_location` points at `result_payload`. Group labels in that payload are digests.
- CSV snapshot: pandas parsed the original cell `ok` from the in-memory bytes, then the load refused because the file changed. The baseline passes the path to `read_csv`, so the same hook parses the swapped bytes and the older identity check then refuses.
- Fingerprint of a mixed object column is `bbc54b92…` on pandas 2.1.4 and 3.0.5, same as the baseline, with warnings treated as errors.
- Privacy, candidate: the 11-digit id is absent from an inferred measure, from nested evidence text, and from another section. Email, `arabic_name`, `name`, `fullName`, and `اسم` are withheld; `column_name` and the mean stay. An 8-digit amount stays, which is the documented limit. Arabic-Indic digits in a note are redacted.
- Trust, candidate: the live report is `verified_relationship`. Its `to_dict`, JSON, copy, a hand-built complete dict, and a subclass are `candidate_relationship`.

## Test quality

The new tests lock the attacks named in the reports: plain dicts, JSON, symlink publication, formula prefixes in the stated set, and the Windows stat split as a simulation. They do not lock the warnings channel or a digest rewrite. The semantic difference on RV-005 is easy to miss if the assertion is only "the load raises", because the baseline also raises after pandas has already parsed the swapped path.

## Governance

D-052 through D-056 are in the log. D-055 matches the register I counted (83 fixed, two partial, 11 open, one duplicate, certification left at 193/232, `G0-0` insufficient). D-056 sends the work on to R4 while R3 is still awaiting review. A self-acceptance that certified `G0-0` and closed `AI-005` is not in this branch. Recording it as done would disagree with the files.

REVIEW_VERDICT: ACCEPT_WITH_FINDINGS
