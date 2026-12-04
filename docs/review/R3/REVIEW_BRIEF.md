# Independent Review of AIDatasetKit Remediation R3

**Reviewer requirement:** a model family **other than Claude** (GPT, Gemini, Grok or similar), or a qualified human. Record your exact model name. Claude wrote, tested, integrated **and accepted** R3 (as acting CTO, decision D-057); that acceptance is not independent. This review is what makes it count.

## 1. Your role

Adversarial reviewer. Find what is wrong, missing or overstated in R3. Treat every "fixed", "PASS" and "verified" as a claim to test. Do not fix code; report findings with minimal reproductions.

## 2. What is under review

| | |
|---|---|
| Repository | `/home/mohammed/AIDatasetKit-r8review`, branch `review/r3-independent` |
| Baseline (before R3) | `8741f0b` (R2 tip after the R1/R2 review fixes). A ready read-only tree: `/home/mohammed/AIDatasetKit-r3base` |
| Candidate (after R3) | **`a833bb8`** (code; CI 16/16, run 47342846985). `fc07dbb`/`a156ea4`/`2174407` add docs only. |
| Runtime diff | `git diff 8741f0b a833bb8 -- aidatasetkit` |
| Earlier review | `docs/review/R1_R2/` (your previous findings RV-001..RV-005 and their repros) |

Read in this order: `docs/evidence/remediation/R3_INTEGRATION_REPORT.md`; the three stream reports `R3_A_*`, `R3_B_*`, `R3_C_*`; `docs/review/R3/CLAIMS_TO_VERIFY.csv` (**your worksheet, 27 claims**); CHANGELOG (R3-A/B/C subsections) and `docs/limitations.md`; `docs/cto/DECISION_LOG.md` D-052..D-057.

## 3. What to do

### A. Verify the claims
For each row of `CLAIMS_TO_VERIFY.csv` (P1/P2 first: R3-021, R3-022, R3-001, R3-003, R3-005, R3-020, R3-023, R3-026):
1. Reproduce the original defect on the baseline tree (read-only, `PYTHONPATH=/home/mohammed/AIDatasetKit-r3base`).
2. Check the candidate against **your own** oracle (stdlib csv, openpyxl read-back, pandas.merge, math.fsum, a hand count, a real subprocess). Do not use the agents' tests as the oracle.
3. Try at least one variant they did not test (dtype, edge size, other entry point: facade, CLI, `to_dict()`, AI context, pickling, Windows-style paths).
4. Fill `reviewer_verdict` (VERIFIED / PARTIAL / REFUTED / REGRESSION / UNVERIFIABLE), `reviewer_evidence`, `reviewer_notes`.

### B. Look for what the claims don't cover (low-confidence areas)
1. **RV-002 trust boundary** (`derive_relationship_kind`, `RelationshipEvidence`, the in-process registry): can a caller obtain `verified_relationship` without running `validate_relationship` on data? (subclassing, `copy.copy`, `pickle`, mutating an issued object, reusing an issued object for different frames, `weakref`/id reuse after GC.)
2. **Privacy** (RV-001/RV-003 follow-up): leak a synthetic identifier, phone, e-mail or (Arabic/English) name into the default AI context through any path: result tables, evidence free text, nested sections, group labels, column names, warnings/limitations strings, multi-dataset context. Also check over-redaction of safe aggregates.
3. **Error contracts**: any public call that still raises a builtin `ValueError`/`TypeError`/`KeyError`/`AttributeError`/`IndexError` on bad input; any `except ValueError` in user code that would now behave differently; lost diagnostics (`__cause__`).
4. **CLI**: exit codes, partial outputs, atomicity on failure, path handling (output equal to input, relative paths, non-ASCII), terminal-control leaks, formula neutralisation bypasses (leading whitespace, quotes, Unicode lookalikes, DDE payloads).
5. **Publication** (SEC-011/012/013): symlink/junction tricks, `..` components, TOCTOU windows, special files.
6. **CSV snapshot** (RV-005, NEW-R3I-003): memory bound, encodings, BOM, very long lines, files growing during read, and Windows semantics.
7. **Governance**: do the register numbers match reality; is D-057 (Claude accepting its own R3, certifying G0-0, closing AI-005) defensible?

### C. Do not
- Modify `aidatasetkit/`, `tests/`, `docs/audit/`, `docs/cto/`. Write only under `docs/review/R3/`; commit only to `review/r3-independent`. Do not push, merge, tag or publish.
- Synthetic data only; no downloads.
- The machine has 7 GB RAM, under 2 GB free disk, and **other Claude agents are running R4 tests in parallel**: run probes in subprocesses with memory limits; never run the full test suite; no large files.

## 4. Environment

```bash
cd /home/mohammed/AIDatasetKit-r8review
PY=~/.venvs/aidk-r1/bin/python                 # py3.12, pandas 3.0.5, scipy 1.18
PYMIN=~/.cache/aidk-r1c-min/bin/python         # py3.11, pandas 2.1.4, numpy 1.26.4, scipy 1.11.4
PYTHONPATH=$PWD $PY -m pytest -q -p no:cacheprovider --basetemp=$HOME/.cache/aidk-pytest/r3rev-1 tests/unit/<file>.py
PYTHONPATH=$PWD $PY -m aidatasetkit.cli transform <in.csv> --recipe <r.json> --output <out.csv>
```
Always set `PYTHONPATH=<tree under test>` and print `aidatasetkit.__file__`. **Import pitfall:** `python -c`/`python script.py` put the current or script directory first on `sys.path`; run baseline checks from `~` or with `python -P`. The minimum venv has an editable install pointing at `~/AIDatasetKit-r1` (now on branch `r4-candidate`): always set `PYTHONPATH` explicitly.

## 5. Deliverables (under `docs/review/R3/`)
1. `CLAIMS_TO_VERIFY.csv` with the reviewer columns filled for every row.
2. `REVIEWER_FINDINGS.csv`: ids `RV3-001`, `RV3-002`, …; columns as in the header; severity P0–P3 (P0 data corruption / security or privacy breach on defaults; P1 wrong result labelled valid or silent data loss; P2 wrong result in a non-default path or misleading status; P3 minor/doc).
3. `repro/`: one minimal script per finding, printing expected and observed, under 60 s.
4. `INDEPENDENT_REVIEW_REPORT.md`: model name/version and date; scope covered and not covered; verdict counts; findings by severity; test-quality notes; governance discrepancies (incl. D-057); final line `REVIEW_VERDICT: ACCEPT | ACCEPT_WITH_FINDINGS | REJECT`.

Commit with messages starting `review(r3):`, then say you are done. Claude records every finding in the registers without filtering and fixes confirmed defects in the next wave.
