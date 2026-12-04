# R3-C: evidence, publication and residuals

Branch `r3c-candidate`, cut from `8741f0b` (r2-candidate after R1, R2 and the
independent-review fixes). Scope: CTO-039 R3-C findings plus the CTO-039
additions A–D. Not pushed, merged or tagged. Synthetic data only.

Evidence lives in `docs/evidence/remediation/R3_C/`:
- `probes/`: R3-C probes (`privacy_matrix.py`, `rv002_complete_forgery.py`,
  `rv005_limit_bypass.py`).
- `outputs/*_base.out` and `*_cand.out`: the frozen audit probes t09/t11, the
  reviewer repros rv001–rv005, and the R3-C probes, run on the baseline tree
  (`git archive 8741f0b`) and on this branch.
- The frozen probes were copied to a scratch directory before running.
- t09 ran under `ulimit -v 2000000`.
- On the candidate, the last line of t09 raises `FileNotFoundError`. That comes
  from the probe itself: it lists `runs/` after the newline-name publish, which
  is now refused, so nothing was published.

## Status per finding

| Finding | Status proposed | Tests (oracle) |
|---|---|---|
| SEC-011 | FIXED | `test_r3c_publication.py` (filesystem: symlink, FIFO, `/dev/zero`) |
| SEC-012 | FIXED (residual: concurrent-writer race, documented) | `test_r3c_publication.py` (nothing under `outside/`) |
| SEC-013 | FIXED | `test_r3c_publication.py` |
| SEC-014 | FIXED (tripwire, not proof) | `test_r3c_offline_scan.py` (16 audit fixtures; clean package) |
| AI-004 | FIXED | `test_r3c_context.py` (sizes of contexts without a section) |
| AI-005 | PARTIALLY_FIXED (integrator decision needed) | `test_r3c_context.py` |
| DEF-G12-003 | FIXED (signposted; values via `result_payload`) | `test_r3c_context.py` (numpy means) |
| NEW-R2A-002 (= RV-004) | FIXED | `test_r3c_relationships.py` (`pandas.merge`, join frame length) |
| NEW-R2C-001 | FIXED | `test_r3c_statistics_sum.py` (`Fraction`, `math.fsum`) |
| RV-005 | FIXED | `test_r3c_ingestion_snapshot.py` (bytes handed to pandas) |
| RV-002 (CTO-039 A) | FIXED under a documented in-process trust model | `test_r3c_relationships.py` |
| CTO-039 B (privacy) | Two gaps FIXED; residual limits documented | `test_r3c_context.py`, `probes/privacy_matrix.py` |
| NEW-R3C-001 (new, P3) | FIXED | `test_r3c_relationships.py` |

## Findings

### SEC-011: publication reader follows links and reads unbounded

**Root cause.** `read_current` used `Path.read_bytes()` on `CURRENT`, on the manifest and on each member:
- it followed symlinks;
- it read FIFOs and devices without bound;
- it compared sizes only after reading.

**Fix.** Added `_read_bounded`, used for all three:
- It opens with `O_NOFOLLOW | O_NONBLOCK`. Where `O_NOFOLLOW` is missing (Windows), it uses `lstat`, then open, then `fstat` and compares identities. That race is retried for `CURRENT` only.
- It requires `S_ISREG`.
- It reads at most `limit + 1` bytes:

  | File | Limit |
  |---|---|
  | member | the manifest's declared size, which must be a non-negative int and not a bool |
  | manifest | 4 MiB |
  | `CURRENT` | 64 KiB |

- `runs/` and `runs/<id>` must be real directories.
- The writer refuses to write a manifest larger than the reader accepts.

**Before → after** (t09):

| Case | Before | After |
|---|---|---|
| Member symlinked to an outside file | `b'TOP-SECRET-CANARY\n'` | `CorruptPublicationError` |
| Member → `/dev/zero` | `MemoryError` at about 1.27 GB | `CorruptPublicationError` |
| `manifest.json` → `/dev/zero` | `MemoryError` at about 1.27 GB | `CorruptPublicationError` |
| FIFO member or manifest | Blocks (the test times out on baseline) | Refused immediately |

`/dev/zero` is checked in a bounded child: peak growth stays under 64 MB.

**Reassessment (D).** These are unsafe behaviours confirmed under the documented model, in which the output directory may hold someone else's files. They are fixed in code, not only documented.

### SEC-012: writer writes outside the output directory through a planted link

**Root cause.** `mkdir(exist_ok=True)` accepts an existing symlinked directory.

**Fix.**
- `_ensure_own_directory` refuses a `runs/` or `.staging/` that is a symlink or not a directory, before anything is written.
- `runs/` is checked again just before the rename.
- The staging directory must `realpath` inside `output`.
- `_discard` never traverses a link.

**Before → after** (t09): 3 files were written under `outside/`; now `PublicationError` and 0 files. A file or a dangling link in place of `runs/` is also refused.

**Residual.** The checks are path-based, not descriptor-based, so a process that writes into `output` *during* a publish can race them. Such a process can also rewrite `CURRENT` directly. This is documented in SECURITY.md and in limitations.md.

SECURITY.md:
- The "writes nothing outside the output directory" sentence is now qualified.
- The stale scope ("a DataFrame or a CSV file") is corrected.

### SEC-013: trailing newline in names

**Fix.** `_FILE_NAME` and `_RUN_ID` now use `fullmatch`.

**Before → after:** `'audit.json\n'` used to be published and read back; it is now refused with `PublicationError`. A pointer whose run id ends in a newline is refused with `CorruptPublicationError`.

### SEC-014: offline / deserialisation tripwire

**Fix.** The scanner now:
- resolves import aliases;
- folds constant strings (`"pick"+"le"`);
- flags `getattr(builtins, ...)` and `importlib.import_module` / `__import__` of a forbidden module;
- flags `numpy.load(allow_pickle=...)` and `shell=...`;
- flags `os.system`, `os.popen`, `os.exec*` and `os.spawn*`;
- flags `compile` and `read_pickle` on any receiver;
- covers joblib, torch, marshal, dill, `xml.dom.minidom` and `xml.sax`.

**Before → after:** the t11 fixtures went from 3/16 flagged to 16/16. The real package still scans `[]`. Six safe spellings, including `re.compile`, `np.load` without pickle, `xml.etree` and dynamic `import_module(name)`, are not flagged.

**Out-of-range citation.** `offline.py:253-346` is cited in `docs/audit/SECURITY_REVIEW.md`, which is frozen. The file now has 251 lines, so the cited range is still out of range. The register note should point to `aidatasetkit/security/offline.py` as a whole. No R3-C edit is possible, because docs/audit is frozen.

### AI-004: omission order drops too much

**Root cause.** The greedy omission kept dropping sections in the fixed order until the context fit.

**Fix.** After the context fits, each section dropped earlier is restored, most protected first, and kept if the document still fits.

**Before → after** (audit fixture, budget 3124):

| | statistics | temporal | Size |
|---|---|---|---|
| Before | omitted | omitted | 2432 |
| After | present | omitted | 2926 |

### AI-005: budget floor below the empty-context size

**Partial fix.**
- A sub-floor budget raises `ValidationError` instead of bare `ValueError`.
- The refusal message states the smallest size the inputs allow.
- The behaviour is documented in the `ContextLimits` docstring and in limitations.md.

**Not done: raising the floor to at least 1.9 KB.** These tests and callers outside R3-C ownership rely on 1024 and 1500-byte budgets producing `ContextResourceLimitError`:
- `test_g9_r_analytical_context.py:136`
- `test_g10_final_security_gates.py:107`
- `test_g10_w1_resource_safety.py:48`
- `test_g12_w4_agent_context.py:137`
- `benchmark/cases.py:1123`

Raising the floor would turn those into `ValidationError`. **Integrator decision:** either keep the current behaviour (documented) or raise the floor and update those five sites.

### DEF-G12-003: segment comparison serialises evidence only

`to_dict()` stays evidence-only by design (the frame holds segment labels) and now carries `values_location`, which points to `evidence.result_payload()`. The test checks `a_value` / `b_value` against numpy means.

### NEW-R2A-002 (= RV-004): projected join rows for an empty-valid relationship

**Fix.** `_empty_valid_projected` counts the rows of the side(s) that `how` keeps, after the `null_keys="drop"` filter the join engine applies. It equals:
- `pandas.merge(...)` row count, with null-key rows dropped as the engine does;
- `len(apply_validated_join(...).frame)`.

This holds for all four `how` values, with either side empty.

**Before → after** (reviewer repro): `observed_projected` was 0, now 2.

### NEW-R3C-001 (new, P3, fixed): empty-valid report ignored the null-key policy

**Repro:** a 2-row left side with a null key, an empty right side, and `null_keys="error"`.

**Before:** `validate_relationship` returned `EMPTY_VALID` with no violations, while `apply_validated_join` raised for the same inputs. The report and the engine disagreed. It also reported `left_null_key_rows=0`.

**After:**
- `null_keys="error"`: `INVALID` with `null_keys_present`.
- `null_keys="drop"`: counted, with a `null_key_rows_present:n` warning.

**Proposed severity:** P3. Validation said "valid" for an input the join refuses, and nothing wrong was returned.

### NEW-R2C-001: `StatisticsEngine.sum`

**Fix.**
- Normal path: `math.fsum`, which is correctly rounded.
- When `fsum` overflows on an intermediate partial: an exact integer sum, with mantissas grouped by exponent and rounded once through `Fraction`.
- A total beyond float64 returns ±inf.
- Inputs containing inf or NaN still use `numpy.sum`.

**Before → after:** `[1e16, 1, -1e16]` gave 0.0 and now gives 1.0.

**Oracles:** wide-magnitude random samples and overflow cases are compared with the exact rational sum. Decimal, nullable `Float64` / `Int64` inputs, NaN-omit and empty inputs are covered.

**Cost:** about 0.2 s per 2 million values, roughly 50x `numpy.sum`. Documented.

### RV-005 (CTO-039 C): CSV validated and parsed from different reads

**Root cause.** `plan_delimited` and `pandas.read_csv` opened the path separately, so pandas parsed whatever bytes were there at parse time.

**Fix.**
- `_read_snapshot` opens one descriptor. The open is non-blocking, so a FIFO cannot hang it, and `fstat` must report `S_ISREG`.
- It reads at most `max_source_bytes + 1` bytes; more is `FileSizeLimitError`.
- It compares `fstat` identity (device, inode, size, mtime_ns, ctime_ns) before and after the read.
- `plan_delimited(..., data=snapshot)` and `pd.read_csv(io.BytesIO(snapshot))` parse those same bytes. `BytesIO` over `bytes` shares the buffer, so there is no second copy.
- The encoding probe reads the first 64 KiB of the snapshot. For other text formats it reads a bounded 64 KiB probe. `detect_text_encoding` used to read the whole file.
- The R1 post-parse identity check is kept, so a file changed after the read is still refused, as in SEC-007.

**Tests.** Each change is applied either after validation or during the read:

| Change | Result |
|---|---|
| In-place rewrite | Refused, or accepted only as one consistent version |
| `os.replace` with another file | Refused |
| Truncation | Refused |
| Append | Refused |
| Growth to 256 MiB after the size check | `FileSizeLimitError`, peak growth under 32 MB |
| FIFO swapped in | `InputNotFoundError`, no hang |

In every case, pandas never sees unvalidated bytes.

**Severity reassessment.** Can the resource limits be bypassed before the refusal? **Yes, on baseline:**
- Setup: a 50 MB single-field file swapped in after validation, with `max_source_bytes=1000` and `max_field_length=10`.
- Pandas parsed it from the path, and peak RSS grew by 148 MB before `MalformedInputError`.
- So every ingestion limit (bytes, field, rows, cells) was bypassed for the parse. Memory scales with the swapped file.

**On the candidate:** pandas parsed the 5-byte snapshot, with 5 MB growth.

**Proposed severity:** keep P3, consistent with SEC-007. The precondition is concurrent write access to the input path. The impact is availability only: no wrong table was ever returned. The integrator may raise it to P2 if untrusted multi-tenant ingestion is in scope.

**Behaviour change:** peak memory now includes the file bytes (at most `max_source_bytes`, 64 MiB by default). With `max_source_bytes=None` the whole file is held in memory.

### RV-002 (CTO-039 A): relationship trust boundary

**Model.** Evidence counts by in-process provenance, not by its shape. Verified requires one of:
- (a) a `RelationshipValidationReport` that `validate_relationship` created in this process. Each report is registered by id in a `WeakValueDictionary` when created; the class gained `weakref_slot=True` and stays frozen.
- (b) the unmodified `RelationshipEvidence` (a `dict` subclass) returned by `relationship_payload` / `build_multi_dataset_context`. It is registered together with a SHA-256 of its canonical JSON.

**How each input type is classified:**

| Input | Kind |
|---|---|
| (1) Results of the library's validation path | verified |
| (2) Caller-supplied relationship claims, including a complete `to_dict()` | `candidate_relationship` |
| (3) Discovery candidates | `candidate_relationship`, as before |
| (4) Serialised reports of unverifiable origin: a JSON round trip, a copy, or a payload edited after issue (the digest catches that) | `candidate_relationship` |
| (5) Trusted, verified results under the documented model | verified |

**Why `candidate` and not `insufficient_evidence`:** a complete claim names a concrete key pairing that someone says joins, which is exactly what a candidate is ("validate before joining"). A flag-only fragment (the reviewer repro) stays `insufficient_evidence`.

A note `unverified_relationship_claims: n` is added to the section's limitations.

Report objects nested in a mapping are accepted and serialised via `to_dict()`. A report object built by hand (not issued) is a claim. No cryptographic authenticity is claimed.

**Before → after:**

| Input | Before | After |
|---|---|---|
| Complete `to_dict()` as a plain dict | `verified_relationship` | `candidate_relationship` |
| JSON round trip | `verified_relationship` | `candidate_relationship` |

Library paths stay verified: the report object, `relationship_payload`, `build_multi_dataset_context`, `apply_validated_join(...).relationship`, and `{"verified": [report]}`.

**Existing tests changed (not weakened; the CTO-039 model contradicts their old expectation):**
- `test_r1b_privacy_truth.py::test_verified_requires_validated_evidence`: a `to_dict()` is now `candidate_relationship`.
- `test_r1b_privacy_truth.py::test_mixed_sections`: passes the report object, so it still exercises `mixed`.
- `test_r2_review_findings.py::test_rv002_a_real_report_is_still_verified`: the dict is a candidate, and the issued object is verified.

These files are outside R3-C's test ownership. The edits were required by CTO-039 A.

### CTO-039 B: privacy follow-up

`probes/privacy_matrix.py` checks 21 cases on both trees.

**Already correct on baseline and still correct:**
- an 11-digit integer, including as `.0`, in an inferred measure and repeated in evidence;
- an ID as a text column, with dashes, or with leading zeros;
- a group label;
- Arabic and English names: `name`, `customer_name`, `الاسم`, nested;
- e-mail;
- a phone number under a phone key;
- safe aggregates and structural names.

**Gaps fixed:**
1. A value withheld from one result table was still printed in another section (`statistics={"top_customer": ID}`). Withheld values are now scrubbed across all sections.
2. A phone number inside free text (`"call 0912345678"`, Arabic text, `+249…`) was in clear. Runs of nine or more consecutive digits outside words, decimals, digests and timestamps are now redacted. Timestamps, run ids and `sha256:` digests survive (tested).

**Documented residuals** (limitations.md):
- an 8-digit identifier in an inferred measure, pinned by a test as an honest limit;
- numbers placed directly in caller mappings;
- separator-written identifiers inside longer text;
- a pre-existing over-redaction of digit-only text values such as `"3.14159265358979"`.

## Exceptions (library-exception conversion)

**Converted to `ValidationError`:** `ContextLimits`, `as_mapping`, `section present without payload`, `RelationshipContract` (9 sites), `compare_segments` (5 sites).

The internal datetime-endpoint checks in `evidence/types.py` raise `EvidenceError` directly. They no longer route through `ValueError`.

**Dependency on R3-B.** Two existing tests catch `ValueError`:
- `test_g9_r_analytical_context.py::test_context_limits_reject_invalid_budgets`
- `test_r2a_aggregation.py::test_num024_resolved_policy_is_recorded`

They fail on this branch alone and pass once R3-B's `ValidationError(AIDatasetKitError, ValueError)` is present. This was verified by overlaying R3-B's uncommitted `core/exceptions.py` onto this branch in a scratch copy: 116 passed. **Merge R3-B before or together with R3-C.**

After that merge, the two `as_mapping` sites (formerly `TypeError`) could become R3-B's `ValidationTypeError`; it does not exist on this base.

## Gates

- Ruff: clean, on `aidatasetkit`, the R3-C tests, the two edited tests and the probes.
- `scripts/mypy_ratchet.py`: 89 errors, baseline 89, exit 0. No new errors and no new ignores.
- Targeted tests: see the final section below.

## Targeted test results (both stacks)

The 41 files listed in `R3_C/outputs/targeted_tests_files.txt`: the R3-C tests plus the existing tests of every module changed (publication, ingestion, R1-A/B/C, R2, relationship/join, context, agent context, security guards, statistics, trends, facade, architecture boundaries).

| Stack | Result |
|---|---|
| py3.12, pandas 3.0.5 | 1737 passed, 1 skipped, 2 failed |
| py3.11, pandas 2.1.4, scipy 1.11.4 | 1575 passed, 7 skipped, 2 failed |

The same 2 tests fail on both stacks:
- `test_g9_r_analytical_context.py::test_context_limits_reject_invalid_budgets`
- `test_r2a_aggregation.py::test_num024_resolved_policy_is_recorded`

Both use `pytest.raises(ValueError)` against sites now converted to `ValidationError`. With R3-B's `core/exceptions.py` overlaid, both pass on both stacks (75 passed in those two files on py3.11; 116 passed on py3.12 together with the R3-C context and relationship tests).

R3-C new tests: 98 (publication 24, ingestion snapshot 13, relationships 22, sum 12, offline scan 8, context 19). Against the baseline tree:

| File | Failing on baseline |
|---|---|
| publication | 9/24 |
| ingestion snapshot | 10/13 |
| sum | 9/12 |
| context | 9/19 |
| relationships | fails at import (`is_issued_report` is new) |
| offline scan | the 16-fixture test fails, with 13 fixtures missed |

These are the "failing before, passing after" criteria. The tests that pass on baseline are regression guards.
