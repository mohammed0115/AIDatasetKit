# Independent Review of AIDatasetKit Remediation R1 + R2

**Reviewer requirement:** a model family **other than Claude** (GPT, Gemini or similar), or a qualified human.

Record your exact model name in your report. A Claude model of any version or account does **not** satisfy this review. The work under review was written, tested and integrated by Claude agents. Their self-review has no independence.

## 1. Your role

You are an **adversarial reviewer**. Your job is to find what is wrong, missing or overstated in the R1 and R2 remediation of AIDatasetKit. This is a Python data-analysis library, built on pandas, numpy, scipy and pyarrow.

- **Do not trust the reports.** Treat every "fixed", "verified" and "MATCH" as a claim to test.
- **Do not fix the code.** Report findings with reproductions. Fixes come in a later wave.
- A confirmed defect with a minimal reproduction is worth more than a long list of style remarks.

## 2. What is under review

| | |
|---|---|
| Repository | `/home/mohammed/AIDatasetKit-r8review` (git worktree), branch `review/r1-r2-independent` |
| Baseline (before remediation) | `29a0f99`. The runtime is identical to main `350c9fe`. |
| Candidate (after R1 + R2) | **`b6d9eb8`** (code). `199917e` adds docs only. |
| Runtime diff | `git diff 29a0f99 b6d9eb8 -- aidatasetkit`: 35 files, +3859 / −696 |
| Test diff | `git diff 29a0f99 b6d9eb8 -- tests`: 21 files, +4592 / −7 |
| Remote CI on `b6d9eb8` | 16/16 green: Linux, Windows and macOS; Python 3.11–3.14; minimum and reference stacks |

**Read in this order:**
1. `docs/audit/independent/INDEPENDENT_MASTER_AUDIT.md` and `FINDING_RECONCILIATION.csv`: the original defects, with their expected (oracle) values.
2. `docs/review/R1_R2/CLAIMS_TO_VERIFY.csv`: 58 claimed fixes. **This is your main worksheet.**
3. The 8 reports in `docs/evidence/remediation/`: `R1_A_*`, `R1_B_*`, `R1_C_*`, `R1_INTEGRATION_REPORT.md`, `R2_A_*`, `R2_B_*`, `R2_C_*` and `R2_INTEGRATION_REPORT.md`.
4. `CHANGELOG.md` (R1 and R2 sections) and `docs/limitations.md`.

## 3. What to do

### A. Verify the claims

Work through `CLAIMS_TO_VERIFY.csv`, P1 and release-blocking first. For each claim:

1. Reproduce the original defect on the baseline. A ready baseline tree exists at `/home/mohammed/AIDatasetKit-review` (`29a0f99`). Use it **read-only**: run it with `PYTHONPATH=/home/mohammed/AIDatasetKit-review` and never edit or commit there.
2. Confirm that the candidate behaves as the audit's **expected** value says, using **your own** oracle: scipy, numpy, `fractions.Fraction`, or a hand count. **Do not use the agents' tests as the oracle.**
3. Try at least one **variant the agents did not test**:
   - a different dtype: nullable `Int64`, `Float64`, categorical, tz-aware datetime, `Period`, `Decimal`, bool;
   - an edge size: 0, 1 or 2 rows, all-missing, all-equal;
   - a different entry point: facade, CLI, `to_dict()` and the AI context.
4. Fill in `reviewer_verdict` with one of the values below, plus `reviewer_evidence` (a command or script path, and the observed output) and `reviewer_notes`.

| Verdict | Meaning |
|---|---|
| `VERIFIED` | The fix holds, including your variant. |
| `PARTIAL` | The original case is fixed, but a variant still fails. |
| `REFUTED` | The original case still fails. |
| `REGRESSION` | Fixed, but something else broke. |
| `UNVERIFIABLE` | You could not test it, with the reason. |

### B. Look for what the claims don't cover

These are the areas where the integrator, Claude, is **least confident**. They are pointers, not conclusions. Judge them yourself.

1. **`ingestion/arrow_ipc.py` (new, 154 lines):** a hand-written Arrow IPC / Feather metadata reader that enforces limits before decompression. Security-sensitive parsing of untrusted bytes. Check: malformed flatbuffers, integer overflow in size arithmetic, and footer or metadata lies.
2. **`ingestion/excel.py` and `decoded.py`:** xlsx cells are streamed and the declared `<dimension>` is ignored; archive budgets and compression-ratio limits apply. Check: bypasses through shared strings, inline strings, multiple sheets, ZIP64, data descriptors, and nested or encrypted members.
3. **`evidence/context_builder.py` (+837 lines):** **default-deny privacy** for AI-facing context. A heuristic decides which numbers are "identifier-like" and which columns are safe.
   - Try to leak a synthetic personal value (e-mail, phone, national-ID-like number, name, including Arabic) into the default context through any entry point.
   - Also check the opposite: safe numeric results wrongly destroyed.
   - Synthetic data only.
4. **Truth classes (`derive_relationship_kind`):** can any path still label a candidate or unvalidated relationship `verified_relationship`?
5. **`transform/join.py`:** equality families (bool vs int, naive vs aware, and so on) and the projected join size before `merge`. Check: nullable dtypes, categorical keys, composite keys, mixed `Int64` and `int64`, and whether the projection ever underestimates the real merge.
6. **Behaviour changes that are conventions, not bugs.** Are these defensible and correctly documented?
   - `detect_trend` magnitude is now **per day** for datetime orders.
   - `group_aggregate(missing_groups=...)` defaults to `"keep"`.
   - `deterministic_score` refuses missing values by default.
   - Cramér's V is uncorrected while chi-square keeps Yates on 2x2.
   - `is_effectively_constant` uses scikit-learn's relative bound.
7. **Cross-version semantics:** pandas 2.1.4 / numpy 1.26 / scipy 1.11 versus pandas 3.x / scipy 1.18. Two R2 fixes had to be redone because scipy and pandas behave differently on the floor stack (`mann_whitney_u` ties; `pd.cut` with NaN). Look for more of the same.
8. **Self-confirming tests.** The agent that fixed each defect also wrote its tests. Look for tests that assert the implementation's output instead of an independent oracle, tests that cannot fail, and loosened tolerances.
9. **Governance accuracy.** Do the numbers in the reports and in `docs/cto/OPEN_FINDINGS_REGISTER.csv` / `CERTIFICATION_STATUS_REGISTER.csv` match reality? Check the fixed and open counts, the release blockers, and the 31 capabilities marked `ELIGIBLE_PENDING_R7`.

### C. Do not

- Do not modify anything under `aidatasetkit/`, `tests/` or `docs/audit/` (frozen evidence), or anything under `docs/cto/`.
- Do not push, merge into main, tag or publish.
- Write only under `docs/review/R1_R2/`, and commit only to branch `review/r1-r2-independent`.
- **Synthetic data only.** No real personal data and no downloads.
- The machine has 7 GB of RAM and little free disk. Run resource probes in subprocesses with a memory limit, and never build huge joins, pivots or archives to prove a point.
- **Do not run the full test suite in parallel with anything else.** It takes about 15 minutes, and targeted runs are usually enough.

## 4. Environment

```bash
cd /home/mohammed/AIDatasetKit-r8review

# Reference stack (Python 3.12, pandas 3.0.5, scipy 1.18):
PY=~/.venvs/aidk-r1/bin/python
PYTHONPATH=$PWD $PY -m pytest -q -p no:cacheprovider --basetemp=$HOME/.cache/aidk-pytest/r8-1 tests/unit/<file>.py

# Minimum stack (Python 3.11, pandas 2.1.4, numpy 1.26.4, scipy 1.11.4):
PYMIN=~/.cache/aidk-r1c-min/bin/python
PYTHONPATH=$PWD $PYMIN -c "..."

# Lint and type gates:
PYTHONPATH=$PWD $PY -m ruff check aidatasetkit tests
PYTHONPATH=$PWD $PY scripts/mypy_ratchet.py
```

Always set `PYTHONPATH=<the tree you are testing>`. The reference venv also has an editable install that points at a different checkout.

**Import pitfall:** `python -c` and `python script.py` put the **current directory** (or the script's directory) first on `sys.path`, **ahead of `PYTHONPATH`**.
- If you run a baseline check while your shell sits inside `AIDatasetKit-r8review`, you silently test the candidate.
- Run baseline checks from a neutral directory such as `cd ~`, or use `python -P` on Python 3.11+.
- Always print `aidatasetkit.__file__` in your reproductions.

Example (expected: baseline 0.8, candidate 1.0):
```bash
cd ~
PYTHONPATH=~/AIDatasetKit-review   $PY -c "import aidatasetkit,numpy as np;from aidatasetkit.statistics.association import cramers_v as v;print(aidatasetkit.__file__, v(np.array([[5,0],[0,5]])))"
PYTHONPATH=~/AIDatasetKit-r8review $PY -c "import aidatasetkit,numpy as np;from aidatasetkit.statistics.association import cramers_v as v;print(aidatasetkit.__file__, v(np.array([[5,0],[0,5]])))"
```

The frozen audit probes in `docs/audit/independent/evidence/` hard-code another checkout on `sys.path`, and `numeric_other/d1_positive.py` **overwrites a frozen file beside itself**. Copy a probe to a scratch directory before running it, and use `docs/evidence/remediation/R2_B/probes/run_probe.py <tree> <probe.py>`.

## 5. Deliverables (under `docs/review/R1_R2/`)

1. **`CLAIMS_TO_VERIFY.csv`**, with the three reviewer columns filled in for every row.
2. **`REVIEWER_FINDINGS.csv`**: one row per new or remaining defect.
   - Columns: `id` (RV-001, RV-002, …), `severity` (P0–P3), `release_blocking` (YES or NO), `category` (security, privacy, numerical, integrity, api, test-quality, governance), `location`, `summary`, `reproduction` (a script path under `docs/review/R1_R2/repro/`), `expected`, `observed`, `pandas_versions_affected`.
   - Severity guide:
     - **P0:** data corruption or a security or privacy breach on default settings.
     - **P1:** a wrong result labelled valid, or a silent data loss.
     - **P2:** a wrong result in a non-default path, or a misleading status.
     - **P3:** a minor issue or documentation.
3. **`repro/`**: one minimal, self-contained script per finding. Each script prints its expected and observed values and runs in under 60 seconds.
4. **`INDEPENDENT_REVIEW_REPORT.md`**, containing:
   - your model name and version, and the date;
   - what you reviewed and what you did not;
   - a summary table of verdicts (counts per verdict);
   - new findings by severity;
   - your opinion of each behaviour convention in §3.B.6;
   - test-quality observations;
   - governance discrepancies;
   - a final line: `REVIEW_VERDICT: ACCEPT | ACCEPT_WITH_FINDINGS | REJECT`.

Commit your deliverables to `review/r1-r2-independent` with messages that start `review(r1-r2):`. Then say you are done. The integrator, Claude, reads your branch, records every finding in the registers without filtering, and fixes confirmed defects in a later wave. **Your findings are never silently dropped.**
