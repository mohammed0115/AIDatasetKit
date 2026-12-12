# Limitations

**This page is the canonical list.** Every limitation the library states anywhere
— in an artifact's `known_limitations`, in the README, in the release notes —
appears here, and a test asserts that the artifact's list is a subset of this
page. If two documents ever disagree, this one is right.

## Scope

**Only the classification readiness verdict has been verified end to end.**
Anomaly detection, dimensionality reduction, time series, text, and images are
out of scope. Some of the machinery would appear to work on them; none of it has
been verified for them.

**Regression is verified at the model layer, not at the verdict.** The nine
regressors are held to the same executed capability contracts as the classifiers,
and they reach preprocessing through the same capability triple — the same
registry, the same factory, the same plan. What has *not* been verified for a
regression target is the readiness verdict itself: its thresholds, and the
leakage checks behind it, were built and measured against classification targets.
Class-imbalance reporting correctly does not apply to a continuous target; the
association-based leakage signal has not been re-measured for one. An audit of a
regression target records this in its own warnings.

**Clustering is verified at the model layer, and its metrics are in-sample.** The
six clusterers are held to the same executed capability contracts and reach
preprocessing through the same capability triple. Three limitations are specific
to them and none is a defect to be fixed later:

- **The metrics score the rows the model was fitted on.** There is no target for
  a score to be inflated by and the three metrics are internal, so this is not
  the leakage the supervised layers refuse — but it does mean a silhouette
  describes *this* partition and is not evidence that it will reproduce on new
  data.
- **No default ranking metric exists, deliberately.** All three internal metrics
  reward compact convex clusters, and all three were measured preferring a wrong
  partition to a correct one on non-convex data. A comparison reports the three
  and orders by none.
- **Half the catalogue cannot label an unseen row.** `DBSCAN`, `OPTICS` and
  `AgglomerativeClustering` define no rule for a row they were not fitted on, and
  asking them to assign one is refused rather than approximated.

The readiness verdict has not been verified for a clustering run either. Its
thresholds and its leakage checks were built against a target, and a clustering
frame has none.

**Delimited text, JSON, columnar, Excel and local SQLite files.** `aidatasetkit.ingestion.load_table`
— which the CLI uses — reads `.csv`, `.tsv`, `.json` (an array of flat
objects), `.jsonl`/`.ndjson`, `.parquet`, `.feather`/`.arrow`, `.xlsx`, `.xls`,
`.sqlite` and `.sqlite3` files, a pandas DataFrame, or a list of records, and
nothing else: no `.db`, no PostgreSQL, no SQLAlchemy, no
database URLs, and no cloud storage. A `.txt` file is refused even when it
holds CSV. A SQLite file is one ordinary table, opened read-only. The only
table is selected automatically; more than one needs `table=` or `--table`.
Views, virtual tables, shadow tables that belong to virtual tables, `sqlite_*` tables and caller-supplied SQL are refused. Eligibility uses `PRAGMA table_list` when that catalog classification exists. When it does not, a file that defines a virtual table is refused rather than guessed.
There is no chunked SQLite scan. Parquet and Feather need the optional `parquet` extra (pyarrow);
`.xlsx` needs the `excel` extra (openpyxl) and reads one eligible worksheet.
`.xls` needs the same extra (xlrd 2.x, not a core dependency) and reads one
eligible BIFF worksheet. A core install refuses `.xls`. A file that is HTML,
XML, or a ZIP archive under an `.xls` name is refused. `.xlsm` and `.xlsb`
stay unsupported. The name match is exact: case, spaces and Unicode are kept
as written. One eligible worksheet is selected when `sheet=` is omitted; more
than one needs `sheet=` or the CLI `--sheet` flag. Hidden and very-hidden
worksheets stay eligible. Chartsheets are not worksheets. The selected title
is recorded as `source_selector` with kind `sheet` and is part of the config
fingerprint. The first row is the header. A macro-enabled `.xlsx` is refused.
An `.xls` workbook's macros and VBA are ignored by the reader: they are not
executed, extracted, or described, and that ignore is not a safety verdict.
Formulas are not evaluated. An `.xls` cell keeps only the cached result; a
missing cache is a missing cell, and an Excel error result is refused without
the code or the formula text. Row, column and cell limits, and the
field-length limit, apply to the selected worksheet; the file-size limit still
covers the whole workbook and is applied before the workbook is opened. xlrd may parse inside that accepted byte budget. This is not a streaming reader. A
header with no data rows is
empty input, and a blank data row is kept as missing cells. JSON is read whole (bounded by the source-byte limit),
while JSONL is checked as it streams.

- **Encodings are never guessed by default.** utf-8 (default), utf-8-sig,
  latin-1, cp1256 and cp1252 (Windows-1252, added in R6-fix) are read when
  named; anything else — UTF-16 included — is refused. The opt-in
  `detect_encoding=True` probe is described under "Values, codes and names on
  load (R6-fix)".
- **Delimiters** `,` `;` tab `|` are detected from the first 64 KiB, and the
  whole file is then validated. A file that is consistent under two delimiters
  is refused as ambiguous; a row with too few or too many fields is refused, not
  padded.
- **Resource limits are still guards.** By default files are refused
  above 64 MiB, 1,000,000 data rows, 1,000 columns, 10,000,000 data cells or
  1,000,000 characters in one CSV/TSV field or in one textual or binary cell of
  the selected worksheet. DataFrames and records are checked
  before analysis/materialization as applicable; callers may provide an
  immutable `IngestionLimits` policy. The CLI uses the same finite defaults and
  exposes overrides. The default audit still loads an accepted file as one
  pandas table.
- **Chunked profiling is opt-in and CSV/TSV only.**
  `profile_delimited_chunks` (and `aidatasetkit audit --chunked-profile`) scans
  the whole population in chunks and does not load that population as one
  table. Counts, missing values, finite and infinite counts, minimum, maximum,
  distinct values and duplicate rows are exact. The sum is the correctly
  rounded sum of the finite values (equal to `math.fsum`) and the mean is that
  sum divided by the finite count; if the sum exceeds the float64 range both
  are reported as missing (NUM-020). Distinct values and
  row identity are kept on disk. Quartiles are a bounded deterministic sample
  (`quantile_sample_size`, default 4096), labeled `deterministic_approximation`,
  and are not a verdict input. The chunked command publishes a profile-only
  artifact at stage `profiled` whose verdict is blocked, because quality, task
  detection and preprocessing did not run. Its ingestion record describes the
  file and sets `memory_bytes` to null. The default audit does not call this
  path and keeps the stages `inspected`, `planned` and `prepared`. G1-25 is
  `SUPPORTED_AND_TESTED` for this opt-in CSV/TSV scan. The default audit still
  loads one pandas table.
- **Strict ISO text is recognized and not converted.** A full audit records
  `date_inference` when every non-blank value in a textual column is
  `YYYY-MM-DD`, or `YYYY-MM-DDTHH:MM:SS` with an optional fraction and an
  optional `Z` or numeric `±HH:MM` offset, and at least 8 such values were
  scanned. Slash dates, month names, locale forms, compact dates, year-month
  values, and numbers are not recognized. Nulls and empty strings are ignored;
  surrounding whitespace is not stripped. The loaded values, dtypes,
  operational detected kind, verdict, and dataset fingerprint stay as they
  were. Chunked profiling does not run this scan. G1-22 is
  `SUPPORTED_AND_TESTED` for this recognition. Conversion is not part of it.
- **Synchronous iterables of mappings load through `load_table`.** A
  generator, iterator, or re-iterable container is consumed once, at most one
  pull past `max_records`, shallow-copied, and turned into one DataFrame.
  `max_keys_per_record`, `max_columns`, `max_cells`, and `max_record_chars`
  apply. A generator is closed afterwards. A bare mapping, `str`, `bytes`,
  `bytearray`, `set`, `frozenset`, `range`, and any async iterable are refused.
  There is no streaming profile of that iterable. Blocking iterators, network
  sources, side effects while pulling, hostile mappings, and nested mutable
  values remain the caller's responsibility. `AIDataFacade.load` still
  requires a DataFrame: `facade.load(load_table(source).frame)`. G1-13 is
  `SUPPORTED_AND_TESTED` for this `load_table` ingestion.
- **Not implemented yet:** generators of anything other than mapping records,
  and arbitrary containers that are not a synchronous iterable of mappings.
  A refused input is never published as a new audit.

## Detection

**Leakage detection is statistical.** A feature that encodes the outcome for
reasons the numbers do not show will not be found. See
[safety-model.md](safety-model.md#leakage-what-is-and-is-not-detectable).

**Identifier detection is a heuristic.** A column of distinct values with an
identifier-shaped name is *reported*, never dropped. A genuine measurement that
happens to be unique per row looks the same.

**Scaling applies to the numeric branch only.** A model declaring
`requires_scaling` gets its numeric columns standardised; ordinal-encoded and
one-hot columns are passed through as encoded. For a distance model — `knn` in
either family — an ordinal column arrives with raw integer levels beside
standardised numerics and weighs more in the distance than its spread deserves.
Measured on a three-level ordinal beside one standardised numeric: standard
deviations 1.0 and 0.8165.

**Datetime columns are profiled but never engineered.** No day-of-week, no
month, no elapsed time. Calendar features are a modelling decision.

## Numbers

**Infinity is not supported as a trainable value.** A column containing one is
held back and the run is blocked, with the reason recorded.

**Values beyond the float32 range are not rejected.** Several scikit-learn
estimators cast input to float32 internally, where a finite value above
approximately 3.4e38 becomes infinite and the estimator raises. Profiling does
not currently flag this.

**Very small feature ranges can be discarded by tree models.** scikit-learn
treats a feature as constant when its spread falls below an absolute threshold of
1e-7 after a float32 cast. A quantity recorded in units so small that the whole
column spans less than a ten-millionth is silently dropped by the tree family.
Standardising rescues it. Measured on the regressors as well as the classifiers:
importance 0.9997 at a range of 5.5, 0.2321 at 5.5e-07, and 0.0000 at 5.5e-08.

**A regression target below about 1.5e-8 in standard deviation silently stops
the tree family.** scikit-learn's tree splitter compares a candidate split's
impurity improvement against a tolerance derived from double eps. When the
target's variance falls beneath it, every node looks pure, no split is taken,
and `decision_tree_regressor`, `random_forest_regressor`, `extra_trees_regressor`
and `gradient_boosting_regressor` return the training mean for every row — with
no error, no warning, and a perfectly well-shaped array of finite numbers.
Measured: R² 1.000 at a target standard deviation of 2.2, 0.706 at 2.2e-08, and a
constant prediction at 2.2e-09. `linear_regression`, `ridge_regression`,
`knn_regressor` and `hist_gradient_boosting_regressor` are unaffected. This is
the target-side mirror of the feature-side threshold above. Rescaling the target
rescues it; the library will not do that for you, because the units of the thing
being predicted are yours.

**StandardScaler overflows above a magnitude near 1e200, and underflows below
about 1e-161.** The variance pass squares each value. Above the range, a column
of finite float64 values produces an all-`NaN` scaled column and a numpy
`RuntimeWarning`; no built-in model can reach that silently, because no model
both requires scaling and consumes `NaN` natively, so the `NaN` reaches an
estimator that refuses it — though the resulting error names `NaN` rather than
the overflow behind it. Below the range the variance underflows to exactly zero,
scikit-learn sets `scale_ = 1.0`, and the column passes through **completely
unscaled** with no warning at all — so a model that asked for scaling silently
does not get it. That direction is the quieter of the two.

## Data integrity policies (R1)

**Missing group keys** (`aggregate_by_period`, `financial_trend`):
- With `missing_groups="keep"` (the default), rows whose group key is missing
  form their own null-keyed group. They are counted in the
  `missing_group_key_rows` metric and named in a warning.
- `"refuse"` raises with counts only.
- There is no silent exclusion policy.
- `group_aggregate` and `pivot` take `missing_groups`. `group_aggregate`
  defaults to `"keep"`; `pivot` defaults to `"drop"`. An explicit drop is
  counted and named in a `dropped_missing_group_rows:<n>` warning.

**Unmatched fact rows** (`cross_dataset_aggregate`):
- With `unmatched_facts="report"` (the default), the result counts the
  aggregated, retained and excluded fact rows. Each sum reconciles as
  input = aggregated + excluded, and unknown amounts are counted, never
  treated as 0.
- The result status is `fact_coverage_incomplete`.
- `"refuse"` raises instead.
- `relationship.status` still reports the contract verdict separately.

**Join key equality:**
- Keys must belong to the same equality family. bool vs number, naive vs
  tz-aware datetime, timedelta vs number and text vs number are refused
  before the merge.
- Cast explicitly if the pairing is intended.

**Memory:**
- The ingestion limits bound declared and decoded sizes before
  materialisation. They are **not** a hard memory ceiling: openpyxl reads
  shared strings eagerly within the budget.
- A Parquet footer that understates its page sizes costs one decoded batch
  before refusal.
- While a CSV field exceeds the current global limit, the raised global is
  briefly visible to other code in the process.

## Numerical conventions and policies (R2)

**Aggregation:**
- **Aggregations skip missing values.** A `sum` over a group with no observed
  value is missing, not 0. It is counted in `sum_no_observed_values:<name>:<n>`.
  A partly observed group sums its observed values only, and the skipped
  values are counted in `sum_skipped_missing_values:<name>:<n>`. Use `count`
  for the observed count, or `financial_trend`, which reports a period total
  only when every row carries it.
- **`sum`, `mean`, `median` and `std` refuse text, bool and categorical
  columns.** Cast explicitly, for example to compute a proportion of true.
- **Amounts are float64.** Integers above 2**53 lose units, and a small
  difference between very large amounts can cancel (NUM-028). When that
  matters, use integer minor units or exact arithmetic outside the library.
  `Decimal` object columns are summed exactly by `group_aggregate`, but
  `financial_trend` converts them to float64.
- **Cross-dataset aggregation** reduces dimension-side columns only with
  `min`/`max` under one-to-many and many-to-one. Aggregate dimension measures
  on the dimension table.
- **inf in an aggregation** is reported (`non_finite_values:<name>:<n>`), not
  refused.

**Time series:**
- **Trend time axis.** `detect_trend` fits the slope against the real time
  axis: order units, days for datetimes, periods for `Period`.
  - When `order_by` is text (for example `"2024-01"` labels), the slope is per
    sorted row, and a period absent from the rows cannot be seen. The result
    then carries `trend_time_axis_row_position`.
  - Convert the labels to `Period` or datetime to make gaps count.
- **Positional lag in `seasonality_indicators`.** `seasonal_period` counts row
  positions; absent rows are not inserted. Irregular spacing is warned about,
  not corrected. Complete the calendar first, for example with
  `aggregate_by_period(missing_periods="complete")`.
- **Text in signal value columns.** `detect_trend`, `seasonality_indicators`
  and `temporal_anomaly_candidates` coerce non-numeric values to missing and
  count them in `missing_observations_in_series`; they do not refuse them.
- **Forecast cutoffs.** `train_cutoff` must have the order column's type.
  - On a text `order_by`, the cutoff is compared as text, the same order the
    series is sorted in, so labels must sort chronologically as text (ISO
    `YYYY-MM…` does).
  - A cutoff that cannot be compared is refused.
- **`PeriodSpec.week_anchor`** is the last day of the week. Use `SUN` for ISO
  weeks.

**Statistics and scoring:**
- **Chi-square on a 2x2 table uses the Yates continuity correction by
  default.** That is `correction=True`, the scipy and R convention, and the
  result says so in `assumptions`. Cramér's V never uses the correction. The
  small-sample warning fires when any expected count is below 5.
- **Near-constant columns are constant.** z-scores, moments, correlation and
  table scaling treat a column whose values differ only by floating-point
  rounding noise (scikit-learn's relative bound) as constant.
- **`deterministic_score` refuses missing values by default.**
  - `missing="zero"` is an explicit opt-in that counts a missing value as 0
    and records the count in `result.attrs["missing_values_treated_as_zero"]`.
  - Text and infinite values are always refused.
  - For 0–100 scoring with a direction, use `prepare_scoring_inputs` and
    `ScoringInputs.score`.
- **Weighted metrics refuse negative weights and text.**
  `compare_segments(weighted=True)` excludes zero, negative and missing weights
  and counts them in `warnings`.

## CLI and exports (R3-A)

- **`aidatasetkit transform` works** (ARCH-001). It reads any format `audit`
  reads, with the same ingestion limits (`--max-rows`, `--max-cells`, ...), runs
  the recipe on the loaded frame, and writes the output CSV plus a lineage JSON
  (`--lineage-out`, default `<output>.lineage.json`). Both files are staged and
  moved into place only when both are complete: a failed run leaves no output
  and keeps an earlier pair as it was. An output or lineage path equal to the
  input or the recipe is refused. `join_tables` is still Python-API only.
- **Exit codes and error lines** (ARCH-002, CLI part). Every failure is exit 1
  and one `error:` line on stderr: `error: <LibraryErrorType>: <message>` for a
  library error, `error: File not found: <path>`, `error: <OSErrorType>:
  <reason>: <path>`, or `error: InternalError: ... (cause: <type>) Re-run with
  --debug ...` for anything unexpected. The cause's type is named, its text is
  not (it could quote a cell value); `--debug` shows the full traceback. A bad
  recipe (not JSON, not UTF-8) is a `ConfigurationError`. Library messages
  report counts and column names, not cell values; column names are data the
  user supplied and are shown.
- **Terminal output is control-free** (SEC-009). Everything the CLI prints --
  summary, errors, file names, column names -- has C0/C1 controls (including
  ESC, BEL, CR, LF, tab), DEL and the bidi embeddings/overrides/isolates
  (U+202A–U+202E, U+2066–U+2069) replaced by visible `\xNN` / `\uNNNN`
  escapes. Right-to-left text and LRM/RLM are shown unchanged. `report.html`
  is HTML-escaped but may still contain inert control bytes (see the R3-A
  report; renderer is outside R3-A).
- **Formula neutralisation in exports** (SEC-010). `export_csv`, `export_excel`
  and the `transform` output CSV treat a text cell (data or header) starting
  with `=`, `+`, `-`, `@`, tab, CR, LF or full-width `＝ ＋ － ＠` as a formula
  risk. A text cell that is exactly a plain decimal number (`"-5"`, `"+1.5e3"`)
  is not. CSV: the cell gets a leading apostrophe (`'=HYPERLINK(...)`). Excel:
  every text cell is written as a string cell, verbatim, never a formula.
  Numeric, boolean and datetime values -- negative numbers included -- are never
  changed. `ExportResult.limitations` (and the lineage key
  `output_text_policy`) state the policy and the count. Opt out with
  `neutralize_formulas=False` / `--no-formula-neutralization` for a
  machine-to-machine round trip; the opt-out is recorded too. The apostrophe is
  content: a reader that wants the original drops exactly one leading `'`.
  Text such as a phone number `+1 555 0100` is escaped too.
- **Public visualization API** (P13-F03). The dashboard builder and the export
  helpers are importable from `aidatasetkit.visualization` as well as their
  home modules.

## Analytics (open findings, awaiting remediation)

These are confirmed defects recorded for the P14 audit, not accepted
behaviour. They are listed here so nobody relies on them unknowingly.

- **Several results serialise evidence only.** `to_dict()` on, for example,
  `compare_segments` carries fingerprints and parameters but no values. Use
  `result_payload` to give an AI context the numbers (DEF-G12-003). It exports
  numeric measures and declared periods in clear and nothing else by default;
  see "AI context privacy and truth classes" below.
- **Multi-value text is split literally.** No stemming, synonyms or semantic
  matching; case-sensitive unless `casefold=True`.
- **Benchmarks are measurements on one machine**, not guarantees: see
  `docs/evidence/G12_W4_REPORT.md`. The multi-dataset benchmark does not
  measure million-row joins or open-ended relationship discovery.

## Error contracts (R3-B)

- **Library errors are also builtin errors.** `ValidationError` inherits
  `ValueError` and `ValidationTypeError` inherits `TypeError`, for
  compatibility with code written against the earlier bare raises. Catch
  `AIDatasetKitError` (or `ValidationError`) in new code; catching
  `ValueError` also catches unrelated bugs.
- **Remaining bare raises are in files owned by another remediation stream**
  (R3-C: `evidence/context_builder.py`, `evidence/context_types.py`,
  `evidence/types.py`, `contracts/relationship.py`,
  `trends/segment_compare.py`): 28 sites, listed in
  `tests/unit/test_r3b_error_contracts.py::PENDING_OTHER_STREAM`. Until they
  merge, `compare_segments` and `check_dataset_schema_compatibility` can still
  let a raw `TypeError`/`ValueError`/`NotImplementedError` escape on a wrong
  argument kind (`tests/unit/test_r3b_public_fuzz.py::PENDING_OTHER_STREAM`).
- **The fuzz covers the facade delegates**, with one valid call per delegate
  and twelve bad values per parameter plus empty and non-frame inputs. It is
  not an exhaustive search: nested values (an aggregation spec with a bad
  `fn` type, a rule mapping with a list as `column`) and the modelling path
  (`load` ... `predict`) are not fuzzed.
- **Third-party messages are not chained in ingestion.** Ingestion refusals
  built from a parser error (CSV, JSON, Parquet, Feather, Excel, XML, YAML,
  SQLite) are raised `from None` on purpose: those messages can quote file
  content, and the library never puts cell values in its errors. The
  refusal's own message names the cause. Memory exhaustion is the exception:
  its `MemoryError` is kept as `__cause__`.
- **Decoded-size budgets have no knob of their own.** `DecodedSizeLimitError`
  separates them by class, but the budgets stay fixed multiples of
  `max_source_bytes` (8x for an `.xlsx` archive, 4x for Parquet/Feather
  payload); there is no `IngestionLimits.max_decoded_bytes`. Adding one would
  change the public dataclass, the CLI flags and the chunked-profiling limit
  map together; it was left for a release that can make that API change.
- **Error codes are derived from class names** unless a class pins one. A
  renamed exception class must pin its old code to keep it stable.
- **Facade delegates forward `**kwargs`.** Their return types are declared, but
  parameters are checked by the delegated function, not by the facade
  signature. Only the methods in `RECORDED_OPERATIONS` write to the run
  record; analytics delegates carry their own evidence in their results.

## AI context privacy and truth classes

- **Result tables reach an AI context under a default-deny policy.** Only
  numeric non-identifier measures, producer-declared periods and structural
  columns, and columns you allow (`allow_columns`, `column_roles`) are exported
  in clear; group labels are digested; everything else is `"[redacted]"`. The
  rule for "identifier-like" numbers is conservative and fallible in both
  directions: a measure whose values all have eight or more digits, or whose
  name contains a personal or identifier token, is redacted until you declare
  it. In a column inferred to be a measure, any whole-number cell of nine or
  more digits (the length of phone numbers and national IDs) is redacted on its
  own, even when the rest of the column is exported (RV-001); a genuine total
  that large needs `column_roles={"<column>": "measure"}`. See
  [privacy.md](privacy.md).
- **Key and value-pattern redaction is best effort.** It is defence in depth for
  mappings you build yourself, not a boundary, and not complete PII detection.
  Column names are always exported. Text under any key containing the word
  `name` is redacted unless the key names a structural thing (`column_name`,
  `metric_name`, `test_name`, ...), so `arabic_name` or `display_name` is
  redacted (RV-003); numbers under such keys survive.
- **Digests are guessable** for small domains, and there is no minimum group
  size: a per-person aggregate is still that person's record.
- **The relationships truth class is derived from evidence.** Only validation
  reports of caller-declared contracts with status `verified` make a section
  `verified_relationship`; discovery candidates give `candidate_relationship`;
  verified plus candidates, rejections or vacuous validations give `mixed`;
  empty, rejected-only and empty-input ("unverifiable") validations give
  `insufficient_evidence`. A `section_kind` override the evidence does not
  support — verified or mixed without validated reports, `observed_fact` on
  forecasts, a relationship class on another section — is refused, and the
  refusal is recorded in the section `limitations`. A verified M:N contract
  means "verified as M:N", not "safe to aggregate across". A mapping counts as
  a validation report only with the full report shape (contract keys,
  cardinalities, non-negative integer counts and an explicit empty
  `violations` list); a bare `status: "verified"` flag is not evidence (RV-002).
  Since R3-C even a complete mapping is not believed: see "Evidence,
  publication and residuals (R3-C)" below.
- **A withheld table value quoted inside free text in the evidence** (for example `"max was 12345678901"`) is replaced too, on token boundaries, for values of six or more characters; beyond 2000 such values only single tokens are matched (R3 integration).
- **Context `limitations` and `warnings` must be sequences of strings.** A bare
  string is refused.
- **Dashboards digest group and category labels by default**
  (`label_policy="digest"`); `"clear"` is an explicit opt-in.

## Evidence, publication and residuals (R3-C)

- **Verified relationships need library-issued evidence (RV-002, CTO-039).**
  The trust model is in-process provenance, not cryptographic authenticity.
  A relationships section is `verified_relationship` only when its verified
  reports are (a) `RelationshipValidationReport` objects that
  `validate_relationship` created in this process (directly, inside a mapping,
  or via `apply_validated_join(...).relationship`), or (b) the unmodified
  payload object returned by `relationship_payload` /
  `build_multi_dataset_context`, which the library registers with a digest of
  its content. Everything else that claims to be verified -- a `to_dict()`, a
  copy, an edited payload, a report read back from JSON, a report object
  constructed by hand -- is a claim of unverifiable origin and counts as
  `candidate_relationship`, with an `unverified_relationship_claims`
  limitation. To re-establish verification across a process boundary, pass the
  frames and contracts to `build_multi_dataset_context`, which re-runs the
  validation. Code running in the same process can still defeat this (for
  example with `object.__setattr__`); it is a guard against mislabelled data,
  not against hostile code.
- **Privacy follow-up (CTO-039 B).** A value a result table withholds (an
  ID-like integer, a group label) is now replaced in every section of the
  context, not only in that result's evidence. Text containing nine or more
  consecutive digits that are not part of a word, decimal, digest or timestamp
  token (`"call 0912345678"`) is redacted. Still not covered, by design:
  identifiers shorter than nine digits in an inferred measure column (an
  eight-digit customer number looks like an amount), numbers placed directly in
  a mapping you build (`{"top": 12345678901}`; only result tables are
  value-scanned), and identifiers written with separators inside longer text
  (`"call 091-234-5678"`). A whole text value that is only digits and
  separators (including `"3.14159265358979"`) is treated as phone-like and
  redacted. Default-deny by column is the primary control; the digit rules are
  defence in depth and not complete PII detection.
- **Context budget (AI-004, AI-005).** Optional sections are dropped in the
  documented order, and a dropped section is then restored whenever it fits
  beside the sections kept, so a later large section is dropped without also
  dropping an earlier small one. `ContextLimits` still accepts budgets from
  1024 bytes, below the size of an empty context (about 1.9 KB); such a budget
  is refused at assembly with `ContextResourceLimitError`, whose message gives
  the smallest size the inputs allow. Raising the floor was not done because
  existing callers use 1024-1500 byte budgets to obtain that refusal.
- **Publication (SEC-011, SEC-012, SEC-013).** The library never creates links
  in an output directory, so `runs/`, `.staging/`, `CURRENT`, a run directory,
  `manifest.json` or a member that is a symlink, FIFO, device or other
  non-regular file is refused (writer: `PublicationError`; reader:
  `CorruptPublicationError`), and the reader reads at most the expected bytes
  plus one. The checks are path-based: a process that can write into the output
  directory *while* a run is published can still race them, so keep the output
  directory writable only by its owner. The output directory itself may be a
  link (it is your choice). Published names and run ids are matched in full; a
  trailing newline is refused.
- **Delimited ingestion reads one snapshot (RV-005).** CSV/TSV files are read
  once, at most `max_source_bytes + 1` bytes, and validated and parsed from that
  snapshot; peak memory therefore includes the file bytes (bounded by
  `max_source_bytes`, 64 MiB by default) for the duration of the load. With
  `max_source_bytes=None` the whole file is held in memory. A file changed
  during or after the read is still refused.
- **Correctly rounded sum.** `StatisticsEngine.sum` uses `math.fsum` (an exact
  integer sum when `fsum` overflows internally), about 50x slower than
  `numpy.sum` on large arrays (0.2 s for two million values). Other moments
  keep NumPy's pairwise summation.
- **Offline tripwire (SEC-014).** `scan_package_for_forbidden_patterns` resolves
  import aliases and constant-folded names, but cannot see names built from data
  at run time or methods on objects of unknown type; a clean scan means none of
  the listed patterns is spelled in the source.

## Typing and architecture hygiene (R4-C)

- **SQLite hardening needs Python 3.12 (B1).** The SQLite reader applies
  `SQLITE_DBCONFIG_DEFENSIVE=1`, `SQLITE_DBCONFIG_TRUSTED_SCHEMA=0` and
  `SQLITE_DBCONFIG_ENABLE_LOAD_EXTENSION=0` through `Connection.setconfig`,
  which CPython provides from 3.12. On Python 3.11 these three settings are
  **not applied** (they were silently skipped before R4-C; the code now gates
  on `sys.version_info >= (3, 12)`). On every version the file is still opened
  `mode=ro` with `PRAGMA query_only=ON`, only one ordinary table is read, no
  caller SQL is accepted, and the library never calls `enable_load_extension`.
  Use Python 3.12+ when reading SQLite files you do not trust.
- **Text-length statistics cover genuine strings only (LEG-001).** In a
  categorical column, `text.min_length`, `max_length`, `mean_length` and
  `empty_string_count` are measured over `str` values only. Booleans, numbers,
  dates, `Decimal`, bytes and numeric category values are no longer measured
  through their text form, and `b""` is not an empty string. A categorical
  column holding no strings at all reports no lengths and an empty-string count
  of 0. Lengths are Unicode code points (`len`), so a combining sequence counts
  each code point. The audit golden fixtures carry no text summary and are
  unchanged.
- **`ModelFactory.create` is typed `Fittable` (B1).** It was annotated
  `Estimator`, which was wrong for `dbscan`, `optics` and `agglomerative`
  (no `predict`). The returned object is unchanged; type-checked callers that
  call `predict` should narrow with `isinstance(estimator, Estimator)`.
- **Grouped reductions are not one kernel (ARCH-009).** The 14 `.groupby`
  calls in 11 modules stay separate, each with an explicit null-key (`dropna`)
  and ordering (`sort`) policy recorded in `tests/unit/test_r4c_groupby_policy.py`;
  all pass `observed=True`. Group-wise `fill_missing` (ffill/bfill with
  `group_by`) leaves rows whose group key is missing unfilled.
- **Long functions (ARCH-010).** 19 functions remain at 120 lines or more
  (listed in `tests/unit/test_r4c_function_length_ratchet.py`); they may shrink
  but not grow, and no new function may reach 120 lines.
- **Columns are addressed by position or real label (NEW-R4B-001).**
  `multivariate_summary` no longer looks columns up by their text form: a frame
  with columns `0` and `"0"` gets correct correlations (it read `"0"` twice),
  but `columns` in the result still shows text, so both appear as `"0"`; the
  warning `column_labels_share_text_form` says so and the order is the frame's.
  A selected label that occurs more than once in the frame is refused
  (`SchemaError`). `assign_rule_segments` uses a rule's `column` as the real
  label (a rule naming `0` no longer matches a column `"0"`).
  `FrequencyTable.to_dict` refuses (`ValidationError`) a table where distinct
  values share a text form (`1` and `"1"`), which used to merge them into one
  key and lose a count; `to_frame` keeps the values.
- **Helpers kept apart on purpose (ARCH-005).** `segmentation`'s
  frame check (message without the received type), `transform`'s column-name
  check (reports the offending index) and the three module-private `_jsonable`
  helpers differ in behaviour and are documented, not merged. None of those
  three rejects non-finite floats; the inf policy of the evidence serializer,
  the dashboard cell and the AI-context cell is now one documented policy (see R5-B).

## Dependencies and input amplification (R5-A)

- **Dependency floors carry advisories into account, not only tests.** The
  `parquet` extra starts at pyarrow 17.0.0 (CVE-2024-52338 / PYSEC-2024-161 is
  listed for pyarrow below 17; its text names the Arrow R package, and the floor
  was raised rather than argued). The reserved `boosting` extra starts at
  lightgbm 4.6.0 (PYSEC-2024-231). No model imports lightgbm, xgboost or
  catboost yet; the floors only decide what an install of the extra may pull in.
  Advisory feeds list pyarrow 15.0.0 through 23.0.0 (so the 17.0.0 floor) under
  CVE-2026-25087; the advisory says the affected IPC pre-buffering path is not
  exposed in Python, so the floor was not raised further (NEW-R5A-004, for the
  CTO). pytest below 9.0.3 (CVE-2025-71176) remains in both constraint sets;
  it is a development tool only (DEP-001).
- **The cell-text budget also applies on pandas 2.** pandas 2 keeps one Python
  object per shared string, so the fan-out cost memory only on pandas 3; the
  same budget is enforced on both so the accepted inputs do not depend on the
  pandas major.
- **`.xlsx` shared strings.** The streamed cell text of the selected worksheet
  may total at most the archive budget (8 x `max_source_bytes`, 512 MiB of
  characters by default); more is a `DecodedSizeLimitError`
  (`limit_name="max_decoded_bytes"`). The shared string table may hold at most
  `max_cells` entries; it is counted before openpyxl loads it, and more is a
  `CellLimitError`. These are bounds on what is held, not a memory ceiling:
  openpyxl still holds an accepted table at about seven times its XML (10 M
  short entries, about 1.4 GB), and pandas 3 with pyarrow grows a string
  buffer by doubling, so text near the budget can need about twice its size
  while the frame is built. An `ArrowMemoryError` there is reported as
  `ResourceLimitError` (`limit_name="memory"`). A table that declares a DTD is
  refused as malformed.
- **`.xls` is still not streamed.** xlrd reads the whole workbook and parses
  its shared string table on open (about 9x the file's bytes for many short
  strings) and the selected worksheet before the row, column and cell limits
  apply. R5-A removed the padding amplification (a 5 KB file with one far
  cell no longer allocates 16.7 M padding cells) and applies the cell-text
  budget, but a worksheet of real blank cells (MULBLANK records) still costs
  roughly 6x its file size before a cell-limit refusal. For untrusted `.xls`,
  lower `max_source_bytes` or run under an OS memory limit.
- **XML entity expansion depends on the interpreter's expat.** Billion-laughs
  input in a worksheet part is stopped by expat's amplification limits
  (expat >= 2.4.0, bundled with every supported CPython build; a Linux distro
  Python links the system expat). The shared string part refuses any DTD by
  itself.

## Performance and residuals (R5-B)

- **Benchmark figures belong to one machine profile (PERF-007).** The
  committed G11 artifacts (`docs/evidence/artifacts/g11_*.json`) were measured
  on Windows 11, Intel i7-13620H x16, 15.7 GiB RAM, CPython 3.12.16; the G12
  size sweep (`g12_benchmark_sizes.json`) on Linux, Intel i5-3210M x4, 7.2 GiB
  RAM, CPython 3.12.14. Both used pandas 3.0.5 and numpy 2.5.2, so the two sets
  differ by machine, not by pandas or numpy version. Figures from different
  machines are not compared with each other. `scripts/benchmark_suite.py` now
  writes `run_parameters.machine_profile` (OS, CPU model and count, total RAM,
  Python, pandas and numpy versions, a profile `id` and an optional
  `--machine-profile` label) and the 1-minute load average before and after
  the run; `--table` and `--compare` print the profile of each report. No
  figure is a service level, and none was measured on the minimum stack
  (pandas 2.1.4).
- **Chunked file profiling saves memory only at large sizes (PERF-002).**
  Measured at `0afd36d` on the G11 Windows machine
  (`g11_file_profile_memory.json`, `g11_file_profile_chunked_1m.json`,
  `g11_file_profile_memory_gate_b.md`): at 100k rows `profile_delimited_chunks`
  took 8.85 s with a 187 MB peak RSS against 3.28 s and 163 MB for loading and
  profiling the table, so it is slower **and** uses more memory there. At 1M
  rows its peak RSS was 273 MB against 389 MB (about 70%), but it took 260 s
  against 13.1 s (about 20 times slower), and a 3-repetition run did not finish
  within a 1800 s worker timeout (one repetition did, within 3600 s). Where the
  crossover lies between those sizes, and on other machines, was not measured.
  Use the chunked scan for files that do not fit in memory when loaded, not as
  a faster profile.
- **Loading a CSV costs several passes over the file (NEW-R7-002).** Besides
  the pandas parse, `load_table` validates every row with a separate parser
  (limits and parser agreement, R1) and scans the bytes once for values that
  look like codes (leading zeros, integers of 16+ digits; R6-fix). R6-fix's
  scan also matched the mantissa of every full-precision float, so any such
  file was parsed a second time as text and every cell tested in Python: a
  600k-row two-column float file took about 8 s where the audit tree took
  about 1 s. R7 narrowed the scan to whole integers and counts the tokens in
  one pass (results unchanged, compared against the R6-fix code); the same
  file now takes about 3 s on the same shared machine
  (`docs/evidence/remediation/R7/followups/fu_load_timing.out`). Indicative,
  not a service level.
- **Multi-value frequencies are still pure Python per value (PERF-005).**
  R5-B removed per-key row sets, repeated Unicode normalisation of identical
  pieces and redundant missing-value checks; outputs are identical to the
  previous implementation (verified against it on both stacks), except that
  `to_dict()` now refuses groups sharing a text form (see the sweep below). On the R5-B
  test machine (Linux, shared with other processes; indicative medians of 10
  runs) the grouped workload of `t13_sqlite_context_perf.py` went from 3.8–4.2 s
  to 2.3–2.5 s at 200k rows on pandas 3.0.5 (about 1.7x) and from 5.5 s to
  2.4 s on pandas 2.1.4 (about 2.3x). It remains about 3.5–7.5 times slower than
  a vectorised `str.split`/`explode`/`groupby` count, which does not apply the
  library's policy (normalisation, de-duplication, missing-group accounting).
  The 13.3 s at 1M rows in `g12_benchmark_sizes.json` predates R5-B and has
  not been re-measured.
- **One non-finite policy for JSON outputs (ARCH-005).** NaN, `pd.NA` and
  `pd.NaT` are missing values and become `null` in every JSON output. An
  infinity is never silently written as `null`: audit artifacts
  (`canonical_json`) refuse it with `SerializationError`, dashboard panels
  refuse it with `ValidationError` (a panel has no field that could declare a
  replaced value), and agent-context result tables write `null` and count the
  cell in `non_finite_cells` (NaN and infinities together; the sign of an
  infinity is not kept). Dashboard and agent-context cells now share one
  converter, `aidatasetkit.core.serialization.json_scalar`. The three
  module-private `_jsonable` helpers of `transform` and `trends` (see R4-C)
  return in-memory values, not JSON text, and still pass infinities through.
- **`AIDataFacade.transform(..., timeout_seconds=)` (NEW-R4A-001).** The
  facade now forwards a cooperative deadline to `apply_transform`, with the
  same validation and the same `OperationTimeoutError` on expiry (recorded as
  `refused` in the run record). The deadline is cooperative, not a hard
  cancellation.
- **Lineage refuses labels that share a text form (NEW-R4B-002).**
  `AuditBuilder.build` matches lineage outputs to features by text form. A plan
  or lineage mapping handed to it with two distinct labels of the same text
  (`0` and `"0"`) is refused with `SchemaError`; it used to give both features
  the outputs of one of them. The planner already refused such frames, so the
  standard audit path is unchanged.

- **Labels that share a text form are never merged silently (R5-B sweep,
  RV4-001..003).** `AIDataFacade.statistics()` is keyed by the real column
  label: columns `0` and `"0"` get two summaries, and a non-string label is
  its own key (`stats[0]`, no longer `stats["0"]`). Text-keyed JSON mappings
  refuse two labels of one text form with `SerializationError`:
  `TargetProfile.to_dict` class counts and ratios, the audit artifact's target
  class labels and counts, `ColumnKinds.to_dict`, `MultiValueFrequencies.to_dict`
  denominators, and agent-context result tables whose columns include `0` and
  `"0"`. Charts refuse (`InvalidVisualizationRequest`) a category or class
  column where a text and a non-text value read the same; grouped bars now keep
  `1` and `True` as separate categories. The residuals the sweep recorded
  (NEW-R5B-001..003) are fixed in R5-C, below.

## Equality and labels (R5-C)

Policy D-064: a bool is never the same category as a number; text is never the
same label as a number; numbers of different types that are equal (`1`, `1.0`,
`numpy.int64(1)`) are one numeric value.

- **`True`/`1` and `False`/`0` (NEW-R5B-001).** Python treats them as equal,
  so a dict, `value_counts` or `groupby` would count them as one. Results keyed
  by value in a dict cannot hold both, so these refuse a column (object dtype)
  holding a bool and a number equal to it, with `ValidationError`:
  `FrequencyTable`, `TaskDetector` for a classification target, and
  `multi_value_frequencies(by=...)` for the grouping column. A bool next to a
  number it does not equal (`True` and `2`) is counted as before.
  `group_aggregate` returns a frame and keeps them as separate groups (the bool
  key value comes back as the caller's bool). Not changed: `1` and `1.0` stay one
  value at these sites. `pivot` refuses a key column (index or columns) that
  holds a bool and a number equal to it (RV8-001, independent R8 review). Other
  `groupby` sites outside these findings still treat `1` and `True` as one key.
  Cast such columns to one type first.
- **Segments (NEW-R5B-002).** `assign_categorical_segments` labels segments by
  the text of the values, so two distinct values with one text form (`0` and
  `"0"`) are refused with `SchemaError`. `1` and `True` read differently and
  stay two segments. A real value equal to the reserved `<missing>` label is
  still one segment with missing rows (open). `deterministic_score` records
  `attrs["missing_values_treated_as_zero"]` by the column label as given in
  `weights` (was its text).
- **Dataset comparison (NEW-R5B-003).** `compare_datasets` matches columns by
  text. Two distinct labels with one text form, on one side or across the two
  (`0` versus `"0"`), are refused with `SchemaError` instead of a raw
  `KeyError`; a non-text label present on both sides (column `0`) is now
  compared. The result frame and parameters still name columns by text.

## Values, codes and names on load (R6-fix)

One policy for every reader, so a table means the same thing whichever file
format it came in (NEW-R6-001..007, D-063):

- **Only empty cells are missing.** A CSV/TSV cell is missing when it is empty
  (`,,` or `""`). Text such as `NA`, `N/A`, `None`, `null`, `NULL`, `NaN` or
  `#N/A` stays text — `NA` is Namibia's ISO code — exactly as the JSON, XML,
  YAML (`null`/`~` aside, YAML's own null), `.xlsx` and `.xls` readers keep a
  string they are given. When a text column holds one of those common markers,
  a load warning names the column, the markers and their count.
  `LoadOptions(na_values=("NA",))` reads the named texts as missing (CSV/TSV
  only). Consequence: a numeric CSV column that writes its gaps as `NA`
  (Palmer Penguins) loads as text until `na_values` names the marker; the
  quality check then reports it as `possible_numeric_stored_as_text`. Before
  R6-fix the CSV reader applied pandas' default list without a word.
- **Codes keep their text.** A CSV/TSV column that pandas would read as
  numbers is kept as text when one of its values is a digit string with a
  leading zero (`01`, `00123`, `-007`, `01.5`), or, in a column that would be
  float64 (it has a decimal or an empty cell), an integer of 16+ significant
  digits, which float64 cannot hold exactly. A warning names the column. Every
  other numeric column is read exactly as before (byte-identical evidence).
  `LoadOptions(text_columns=(...))` forces text for named columns; an unknown
  name is refused. The rule is about text that a number would change; numeric
  formatting such as `1.50` or `1e3` is still read as the number it writes.
  A `.xlsx` number cell formatted to *display* leading zeros is a number in the
  file and is read as one; a text cell is read as text. An unquoted YAML scalar
  with a leading zero stays text per value (other values of that key may be
  numbers). JSON, XML and SQLite keep the type the file stores.
- **Blank header cells are named by position.** In CSV, TSV, `.xlsx` and
  `.xls` a blank header cell names its column `column_<position>` (1-based)
  and a load warning lists the positions; two blank cells are no longer a
  duplicate-header refusal. A positional name that collides with a real header
  is refused as a duplicate. `header=False` names every column `column_1` ..
  `column_n` (strings, so every transform can address them); it used to number
  them 0 .. n-1 as integers.
- **SQLite columns are typed by the values they store.** SQLite types values,
  not columns. A column holding only INTEGER values (and NULL) is `int64`, or
  nullable `Int64` when a value is NULL; INTEGER and REAL is `float64` (unless
  an integer is beyond 2**53, then `object`); any TEXT or BLOB, or only NULL,
  stays `object` with the values as stored. The declared type is not
  consulted: affinity only converts on insert, and `typeof()` is what the
  database holds. Numbers held in an `object` column from any source
  are still reported by `possible_numeric_stored_as_text` (so preprocessing's
  `numeric_text_policy` still applies), but the message says "stored as Python
  objects, not a numeric dtype" rather than "stored as text".
- **`detect_encoding=True` chooses between cp1256 and cp1252.** After a BOM and
  a strict utf-8 probe (a character cut by the 64 KiB probe's end is not a
  failure), a single-byte file is cp1252 when no byte reads as an Arabic letter
  under cp1256, or when its non-ASCII bytes sit inside Latin words; cp1256 when
  they form Arabic words. One side must outnumber the other 20 to 1, otherwise
  the load is refused with `EncodingError` naming both candidates. The note in
  the warnings says which evidence decided. It is a heuristic over the first
  64 KiB, so naming the encoding stays the safer path; latin-1 is never chosen.
- **Snapshot reads are chunked.** A CSV/TSV snapshot is read in 1 MiB chunks up
  to `max_source_bytes + 1`, so a raised limit no longer reserves that much
  memory for every file. Running out of memory while reading it is
  `ResourceLimitError` (`limit_name="memory"`), not a bare `MemoryError`.
- **Cost.** A CSV/TSV whose bytes contain no field starting with a leading
  zero and no 16-digit run is parsed once, as before. Otherwise the numeric
  columns are re-read as text once to decide. The marker warning is one
  `isin` per text column.
- **Chunked profiling follows the same policy** (missing cells, code columns,
  positional names, `na_values`, `text_columns`), so its population
  fingerprint still equals the loaded table's. Its ingestion warnings carry
  the blank-header note but not the code or marker notes.

## What the artifact records

**A preprocessing decision is a proposal, not a receipt.** The artifact records
what *would* be done to each column and why. It does not prove that any of it was
executed, nor that a model was trained on the data described.

**Configuration you supplied is recorded verbatim.** Ordinal orders and explicit
mappings are your values, and redaction does not touch them — hiding them would
stop the artifact showing which ordering was applied, and would make two
different orderings indistinguishable to the config fingerprint. If those
category names are sensitive, the artifact is sensitive. See
[privacy.md](privacy.md).

## The artifact

**An audit does not prove a model was trained on the data it describes.** It
records what preprocessing *would* do. Connecting an artifact to a trained model
is future work.

**A dataset fingerprint is comparable within one environment.** It is built on
pandas' row hasher, so a different pandas major version can change the digest for
identical data. Every artifact records the versions that produced it. The same
holds for recorded dtype names: pandas 3 reports a text column as `str` where
pandas 2 reports `object`, so the same file audited under the two majors yields
two different, equally correct artifacts. The test suite keeps one exact fixture
per supported major and asserts that they differ in those fields and no others.

**A dataset fingerprint identifies content, not provenance.** It cannot show
where the data came from, who collected it, or whether that was lawful.

**Row and column order are part of dataset identity.** Sorting a file changes its
fingerprint. This is deliberate — see
[audit-artifact.md](audit-artifact.md#identity-and-diffing) — but it will
surprise anyone expecting set semantics.

**Schema compatibility is not promised yet.** Artifacts carry a schema version so
that future migration is possible. No migration path exists today.

## Training and comparison

**A comparison is one split, not cross-validation.** Models are trained on one
training set and judged on one evaluation set, drawn once and shared by every
model in the run. A different seed gives a different split and can give a
different order. Cross-validation is future work; it is not a hidden default.

**Multiclass ROC-AUC is not computed.** It needs an explicit one-vs-rest or
one-vs-one policy and every class present in the evaluation rows. This version
publishes no such policy and reports the metric as not applicable, with that
reason, rather than choosing one silently.

**R² is reported as undefined on a constant evaluation target**, and with fewer
than two evaluation rows. scikit-learn answers a constant target with `1.0` for a
perfect constant prediction and `0.0` for a wrong one — the same `0.0` whether
the prediction is off by 1.5 or by 892.5.

**A ranking is not a recommendation.** It says which model ranked first under one
dataset, one split, one preprocessing contract, one configuration and one metric.
It says nothing about which model suits the problem.

**Timing is observational.** It never decides a ranking and is deliberately
excluded from serialised results, because it would make two identical runs
compare unequal.

See [training-and-comparison.md](training-and-comparison.md).

## Quality findings after the downstream consumer feedback (NEW-CF-001..004)

- **Verdict.** `info` findings never raise the verdict, even when flagged for
  review (D-070). A consequence: a check that should stop a build must be
  `warning` or above; Tukey outliers no longer do. Declare a domain rule if a
  value must not occur.
- **Bounded columns.** Only the unit interval is recognised: a column whose
  finite values all lie in `[0, 1]` has its outliers reported without the
  review flag. A percentage on `[0, 100]`, a count, or a share that happens to
  have no value above 0.5 is not distinguished from any other column, and a
  `[0, 1]` column that is not a share (a probability score, say) is treated as
  bounded too. There is no way yet to declare a column compositional.
- **Class imbalance** is a ratio of class counts (rarest / largest), not a test
  against what a model needs; with many classes a few rare classes are
  reported even if the overall distribution is close to uniform.
- **Linear dependence on wide tables.** Above 50 numeric features only exact
  (numerically exact, singular value below 1e-7 of the largest) dependence is
  reported; strong inexact redundancy is not measured. Above 500 features the
  rank check declines as well, and with no more complete rows than features it
  reports nothing. The `dependent_columns` list is capped at 50 names; the
  full count is in `involved_count`.
- **Numeric dominant values.** See [privacy.md](privacy.md): the default digest
  of a numeric near-constant column's dominant value is weak protection, since
  the median and quartiles are published.

## Second consumer assessment (ADK-1..16)

- Digit normalisation is opt-in on numeric casts only; `load_table` has no digit
  option, so a CSV column of Arabic-Indic digits loads as text. The ASCII comma,
  the Arabic comma (U+060C) and percent signs are not normalised.
- An explicitly `+`-signed integer of 8 or more digits is treated as phone-like
  text, like an E.164 number.
- `parse_dates` with several formats is not chunked.
- The AI-context label rule keeps the `name` of any mapping with exactly the
  keys `name` and `label_type` (a type name); a hand-built payload of that shape
  is trusted as a column label.
- Report translation covers the HTML report's structure (headings, `lang`,
  `dir`) only; Markdown and PDF reports and finding messages stay English. No
  CLI flag for the report language yet.
- `load_table` remains slower than a bare `pandas.read_csv` by design (the
  validating pass and the code re-read, R1/R6).
- The vectorised CSV code gates (ADK-11) trade memory for time: they hold several
  byte-sized NumPy masks over the file snapshot, so peak memory during a load
  rises (22 → 60 MiB traced at 100k rows; of the order of several times the
  file size, bounded by `max_source_bytes`).
- scipy and scikit-learn remain required (ADK-14, D-087).

## Cross-validation (Gen II, W1)

Status: implemented, **not certified** (independent review pending).

- **The interval is optimistic.** The bootstrap interval is of the *mean fold
  score*, resampling the fold scores. Folds share training rows, so the scores
  are not independent and the real uncertainty is wider. With 5 folds the
  interval rests on 5 numbers. Every result states this in its caveats.
- **Fold scores of repeated runs are correlated.** Repeating k-fold with
  different seeds steadies the mean; it does not add independent evidence.
- **The target profile is read once from the whole frame** (task type and class
  list), as model comparison does. Only that description is shared; every
  fitted state (preprocessor, target encoder, model) is fitted per fold.
- **`group_column` and `time_column` are not features.** They decide the folds
  and are dropped before training. A column that is both a grouping and a
  useful feature has to be supplied twice under two names.
- **Groups and time cannot be combined.** scikit-learn has no splitter that keeps
  groups apart and time in order at once; giving both is refused.
- **Time series** folds are drawn over distinct time points, so rows that share
  a timestamp stay on one side. Rows after the last evaluation block are not
  used by any fold; early folds train on little data.
- **A fold failure stops the run.** There is no partial cross-validation
  result: a model that cannot be fitted on one fold raises.
- **External estimators** get the library's conservative preprocessing
  (imputation, scaling, dense one-hot) because their needs are unknown; their
  capabilities are not verified the way registered models' are.
- **Duplicate detection is exact only**, on row hashes of the model columns
  (features and target). Near-duplicates are not detected.
- **The advisor applies fixed rules** (time column, group column, fewer than 300
  rows, task type). It does not inspect row order to detect an undeclared time
  sequence; it only points out datetime columns that were not used.
- Nested cross-validation and hyperparameter search: see the next section.

## Hyper-parameter search (Gen II, W2)

Status: implemented, **not certified** (independent review pending).

- **The best score of a search is optimistic.** The same folds measure every
  configuration and choose the winner. Use `nested_cross_validate` or
  `select_then_evaluate` for the estimate you report; every search says so in
  its caveats.
- **Budgets are checked between trials.** A trial that has started finishes, so
  `max_seconds` can be overrun by one trial (which, with cross-validation, is
  one full k-fold run). The first trial always runs. There is no per-trial
  timeout and no parallel trials.
- **Cancellation is cooperative** and also between trials. A cancelled nested
  run raises instead of returning a partial estimate.
- **The reference run with default parameters costs one extra cross-validation**
  (`compare_to_defaults=False` skips it) and counts against `max_seconds`.
- **The trade-off set uses wall-clock fit time**, which varies from run to run
  and machine to machine; the Pareto set over time is indicative, not
  reproducible. The size axis is a proxy (bytes of NumPy arrays reachable from
  the fitted model), comparable across configurations of one model, not an
  on-disk size.
- **Grid over a continuous range** uses `grid_points` values (default 5), evenly
  spaced or evenly on a log scale, ends included. Values between them are never
  tried.
- **Edge and noise guidance uses fixed rules**: a continuous value within 2% of
  an end (on its own scale) counts as "at the edge"; "within noise" means the
  gain over the defaults is not larger than the larger fold std. Neither is a
  statistical test.
- **Default spaces are starting points**, small (at most 16 configurations) and
  chosen from common practice, not tuned on data. Models with nothing to tune
  (`linear_regression`, the dummy baselines) have none.
- **Bayesian search needs Optuna** (`pip install 'aidatasetkit[optimization]'`).
  Optuna's TPE on a finite space can propose the same configuration twice; each
  proposal is still a trial and counts against the budget.
- **Choices are plain values** (`None`, bool, int, float, str). An estimator or a
  callable as a choice is refused; pass it through `fixed_params` in a separate
  run.
- **Nested cross-validation is expensive**: outer folds x inner folds x trials
  full fits, plus a baseline fit per fold. `budget` applies to each inner
  search.
- **`select_then_evaluate` checks the holdout's columns and, with a
  `time_column`, that it comes after the development rows.** It counts holdout
  rows that are exact copies of development rows; near-duplicates are not
  detected.

## Explanations, calibration, thresholds and subgroups (Gen II, W3)

Status: implemented, **not certified** (independent review pending).

- **Importance is association, not causation.** Permutation, coefficient,
  impurity and SHAP values say how much the fitted model relies on a column,
  not what would happen to the outcome if the column changed. Every result
  carries this in its assumptions.
- **Correlated features split importance.** Shuffling or masking one column
  of a correlated pair leaves the other in place, so both can look weak.
  Permutation, partial dependence and SHAP (independent masker) all create
  rows that may never occur together when features are correlated.
- **The held-out check is exact-match only.** A frame is refused when every row
  equals a training row (feature values and dtypes, via
  `pandas.util.hash_pandas_object`); near-duplicates, or a frame whose dtypes
  changed (integers read back as floats), are not recognised. It guards against
  passing the training frame by mistake; it does not prove independence.
- **Native importance describes the training fit.** Coefficient sizes are
  comparable only when the features were standardised (the caveat says which);
  `feature_importances_` follows each backend's own definition (impurity for
  scikit-learn trees, gain or split counts for the boosting libraries) and is
  biased towards continuous and high-cardinality columns. At the original
  level a column's value is the sum of the absolute values of its encoded
  columns. A calibrated ensemble has no single set and is refused.
- **Partial dependence** varies one column at a time and averages over the other
  columns as they are; it uses scikit-learn's `method="brute"`. Rows missing the
  column are left out (and counted). Integer columns are evaluated through a
  float copy. ICE curves are kept for at most `max_ice_rows` rows (seeded
  sample); the average always uses every row.
- **SHAP needs the `explain` extra** and explains one output: the prediction
  (regression) or one class's probability. Up to 10 transformed columns the
  exact explainer runs (2^10 coalitions per row); above that the permutation
  explainer. Both are additive by construction, and the largest deviation is
  reported. One-hot columns are masked one by one and summed back. Frames above
  `max_rows` (200) are refused rather than run for a long time.
- **Stability** is the mean pairwise Spearman correlation of importances across
  folds (and seeds with `strategy="repeated"`); below 0.7 it is called unstable.
  That line is a rule of thumb, not a test, and folds share training rows, so the
  agreement is optimistic. A feature missing from a fold (an unseen category)
  counts as 0 there.
- **Calibration and thresholds are binary only.** A multiclass target is refused.
  ECE depends on the number and kind of bins; it is computed from
  `calibration_curve`'s bins weighted by their row counts (the one arithmetic
  step written here, D-098).
- **`calibrate_probabilities` fits the preprocessor once on all training rows**;
  only the model and the calibrator are refitted per inner fold. Class weights
  reach the calibration clones only through an estimator's own `class_weight`
  parameter; weighting by `sample_weight` is refused there. Isotonic calibration
  can overfit small data.
- **The threshold minimises cost on the validation rows**, so its cost there is
  optimistic; `apply_threshold` reports the honest one on a holdout and never
  re-tunes. Ties go to the highest threshold. When predicting no positive is
  cheapest, the threshold is set just above the highest validation score.
- **Class weights** apply to classification, through the estimator's
  `class_weight` parameter or `sample_weight` in `fit` (read from the built
  estimator with scikit-learn's own checks); the baseline in `cross_validate`
  stays unweighted. `tune` and `nested_cross_validate` do not take class weights
  yet.
- **Subgroups** are the values of the column you name, as given. A column with
  more than `max_groups` (20) values is refused; bin it first. Group metrics are
  not additive; the row, correct-prediction and squared-error counts are. Small
  groups (under `min_group_rows`, 30) are flagged and left out of the gap. No
  fairness metric or test is computed here (G2-GOV rows, W5).

## Model lifecycle (Gen II, W4)

Status: implemented, **not certified** (independent review pending).

- **skops is required to save or load** (`pip install 'aidatasetkit[persistence]'`,
  `skops>=0.13.0`). Without it both refuse with `MissingDependencyError`; there is
  no pickle or joblib fallback. The signature check and `predict_batch` on an
  in-memory model need nothing extra.
- **The SHA-256 detects change, not authorship.** It is stored in the manifest
  beside the file, so someone who can rewrite both can re-sign a modified
  model. Against that, two things help: the trusted-type check (a forged file
  still cannot make the library construct a type nobody trusted) and
  `expected_sha256=`, a hash you kept somewhere the forger cannot write.
- **Trusting a type trusts its code.** The default list names the library's own
  preprocessing classes and the scikit-learn/NumPy internals its registered
  models produce (trees, boosting losses and bin mappers, neighbour trees,
  calibration wrappers). An external estimator, a boosting backend's model or a
  multiclass `gradient_boosting_classifier` under older skops (which reports
  `_loss.CyHalfMultinomialLoss`) needs `trusted=[...]` on load; the manifest
  lists such types under `trust.requires_caller_trust`.
- **Version policy.** A different major version of scikit-learn or NumPy is
  refused (allow it with `allow_version_mismatch=True`, which warns); a different
  scikit-learn minor version warns (`ModelVersionWarning`); other differences
  (Python, pandas, SciPy, skops) are reported in `version_notes`. skops does not
  promise that state saved under one scikit-learn version means the same under
  another: re-check a reloaded model on held-out rows after any upgrade.
- **Chunked predictions:** labels are identical to a one-shot prediction; a
  probability or regression value may differ in the last bit (about 1e-16),
  because BLAS blocks rows differently for different batch sizes. Save/load
  round trips on the same machine are bit-identical.
- **What the manifest reveals about the training data:** the row count, each
  numeric column's minimum and maximum, and the categories seen in each
  categorical column (up to 200 per column; above that only the count). These
  are real values from the data; do not share a model file more widely than
  those values may travel. Training rows and their hashes are never saved, so
  the held-out guards of W3 cannot recognise a reloaded model's training rows.
- **Signature rules:** a column is required when the fitted preprocessor reads
  it; columns the plan excluded may be absent. Numbers stored as text are parsed
  with `pandas.to_numeric`; text that does not parse is refused, timestamps in a
  numeric column are refused, booleans are read as 0/1. Categories are compared
  as text, as the preprocessor reads them, so `1.0` and `1` are different
  categories. Unseen categories are not reported for a column whose categories
  were too many to list.
- **Evidence is copied, not checked.** The manifest keeps the headline numbers
  of the result records you pass (cross-validation, nested cross-validation,
  holdout selection, threshold selection and evaluation, calibration report);
  the library does not verify that they were computed for this model. A saved
  threshold is evidence only: predictions use the model's own decision rule.
- **Format:** a directory of three files, not a single archive. Copy the whole
  directory. `overwrite=True` replaces only a directory that holds a saved
  model's files and nothing else.

## Monitoring and governance (Gen II, W5)

Status: implemented, **not certified** (independent review pending).

- **Nothing is retrained.** The monitoring engine recommends ("investigate",
  "collect labels", "consider retraining"); no code path in `monitoring` or
  `governance` fits a model, and a test instruments the training entry points
  to prove it. Retraining is your decision and your run.
- **Thresholds are rules of thumb where they say so.** The PSI bands (0.10,
  0.25) are a credit-scoring convention, the 5-point missing-share change and
  the 10%/25% profile shares are this library's conventions, and the
  chi-square "expected count under 5" warning is Cochran's rule. Only the
  significance level applies to a statistical test. Every threshold is in
  `report.thresholds` with its kind and source.
- **Levels need both a test and an effect size.** With many rows a tiny shift
  is significant; a level of `moderate` or `major` also needs a PSI above the
  band. With few rows a large PSI may not be significant and stays `minor`.
- **The PSI is computed here** (no SciPy/scikit-learn function exists): numeric
  bins are reference quantiles (ties collapse bins), zero proportions are
  replaced by 1e-4 without renormalising, and categories are compared as text
  (`1` and `1.0` differ).
- **Multiple testing:** Benjamini-Hochberg controls the false discovery rate
  across the columns of one report, not across reports over time; repeated
  monitoring of the same columns will raise false alarms at the nominal rate.
- **Profile-only references** (a model without its training rows) see only
  values outside the training range, unseen listed categories and missing
  values; a shift inside the range is invisible. A `LoadedModel` or
  `ModelSignature` knows only whether a column ever had missing values in
  training, not the rate.
- **Skipped columns:** datetime columns (they move forward by construction),
  categorical columns with more than 50 distinct reference values (identifier-
  like; `max_categories=`), and columns whose dtype family changed (reported as
  `type_changed`, level `moderate`).
- **Performance checks** support accuracy, precision, recall and f1
  (classification) and mae, mse, rmse and r2 (regression); not ROC-AUC. The
  baseline is a fixed number; its own uncertainty is not included. Rows are
  assumed independent. Each bootstrap resample calls the scikit-learn metric
  once, so 1,000 resamples of f1 on a few hundred rows take a few seconds.
- **Fairness** is defined here for two-class classifiers. The metrics can
  conflict when base rates differ between groups; the library reports them and
  chooses none. The four-fifths remark is a US employment rule of thumb, not a
  test. Group values appear in the report as labels.
- **Data cards** still reveal column names, counts, means, standard deviations,
  quartiles and the median; on a small dataset a quartile can be one person's
  value. The card records no consent, licence or collection process.

## Forecasting (Gen II, W6)

Status: implemented, **not certified** (independent review pending).

- **statsmodels does the modelling.** ETS is `ETSModel`, ARIMA/SARIMA is
  statsmodels' `ARIMA`; their estimates, convergence and intervals are
  statsmodels' own (results differ slightly between statsmodels versions).
  Multiplicative ETS intervals are simulated (1000 paths, fixed seed), so
  they move a little with `random_state`. Intervals assume the model is right;
  the backtest's coverage check is the only test of that.
- **No order or model search.** ARIMA orders and ETS components are yours;
  compare candidates with `rolling_backtest` on the same origins. Choosing
  the best of many candidates on one backtest overstates its accuracy.
- **No seasonal-period inference.** The period is passed explicitly; the
  frequency only suggests a usual one in the guidance. One seasonal period per
  model (no multiple seasonalities, no calendar or holiday effects, no
  exogenous variables).
- **Regular series only.** Rows must be sorted, one per period, evenly spaced
  and complete; nothing is sorted, filled or resampled. Datetime columns need a
  frequency `pandas.infer_freq` can find, integer columns an even step, and
  text labels `frequency=` in the Gen I vocabulary.
- **Guards are rules of thumb:** two full seasons for a seasonal model, eight
  observations for a non-seasonal one (ARIMA: more with higher orders), at most
  200 origins per backtest and 100,000 observations.
- **The baseline verdict is approximate.** "Beats the baseline beyond noise"
  means the percentile bootstrap interval of the mean per-origin difference in
  scaled error is above zero. Origins with overlapping horizons are not
  independent, so the interval is optimistic; under 5 origins no verdict is
  given. The coverage binomial test treats points as independent too.
- **MASE and sMAPE are computed here** (no library function exists): MASE is
  scaled per origin by the in-sample seasonal-naive error of that origin's
  training window (plain naive without a period) and is undefined when that
  error is zero; sMAPE leaves out pairs where actual and forecast are both zero.
- **Fitting warnings are reported, not fixed.** statsmodels' convergence and
  starting-value warnings are recorded per origin in `fit_warnings` and
  counted in the guidance; a forecast from a non-converged fit is still
  returned.
- **Forecast models are not saved.** `save_model` covers scikit-learn models
  only; refit a forecasting model from its spec (recorded in the result with
  the fitted parameters).
- The Gen I baselines (`aidatasetkit.trends.forecast`, `backtest_forecast`)
  are unchanged: they still have no prediction intervals of their own.

## Deep learning (Gen II, W7)

Status: implemented, **not certified** (independent review pending).

- **Tabular MLPs only, CPU only.** One architecture: `n_layers` fully
  connected hidden layers of equal width with ReLU/tanh/GELU and optional
  dropout. No CNN, RNN, Transformer, embedding layers for categories, batch
  normalisation, GPU, mixed precision or distributed training (D-094).
  Categorical columns reach the network one-hot encoded by the library's
  preprocessing (or however you encode them for the estimator).
- **Trees usually win on tables.** Gradient-boosted trees usually match or beat
  an MLP on tabular data; the MLP is offered for comparison, not as a default,
  and is never part of an "every model" comparison (`opt_in`).
- **Reproducibility is per machine and version.** The same seed gives identical
  predictions with the same PyTorch version, thread count and CPU. Another
  PyTorch release or CPU instruction set can change results in the last digits.
  `random_state=None` draws a seed (recorded in `history_`).
- **The internal validation split is small by default** (10% of the rows given
  to `fit`); on a few hundred rows the early-stopping epoch is noisy, and the
  guidance says so under 30 validation rows. The losses in `history_` are the
  training objective on those internal rows, not a held-out score.
- **Budgets are checked between epochs.** `max_seconds` cannot interrupt an
  epoch, and the first epoch always runs; `max_memory_mb` is an estimate of the
  training tensors, parameters, gradients, AdamW state and one batch of
  activations, not a measured peak (PyTorch's own workspace is not counted).
- **`n_threads` sets PyTorch's intra-op threads for the call and restores the
  previous value; inter-op threads are PyTorch's default.** Two threads in one
  process training at the same time would share that process-wide setting.
- **Windows: torch 2.13.0+cpu does not load on Python 3.11.9.** On the CI
  runner that combination fails with `WinError 1114` on `c10.dll`, even when
  torch is imported first; the library raises `MissingDependencyError` saying
  so. The Windows floor cell therefore runs without the `deep` extra; deep on
  Windows is tested with Python 3.12 and torch 2.15. If you see the error,
  install the latest Microsoft Visual C++ Redistributable or use a newer Python
  and torch.
- **Checkpoints are for resuming training, from your own runs.** They are
  written with `torch.save` and read with `torch.load(weights_only=True)`;
  that restricted reader has had bypasses (fixed before the 2.13.0 floor), so a
  checkpoint from someone else is untrusted input. A resume must use the same
  rows and parameters (fingerprint); only the budgets may change. The time
  budget counts per `fit` call.
- **Saved models keep NumPy weights** and are loaded through skops like every
  model; predicting with a loaded MLP still needs PyTorch installed.
- **No MLP-specific explanations.** Permutation importance and partial
  dependence work through the scikit-learn contract; SHAP's model-agnostic
  explainer is slow on networks and there are no gradient-based attributions.
- **The `deep` extra is not in `all`** (size). `pip install aidatasetkit[deep]`
  from PyPI on Linux installs the CUDA build of torch; install the CPU wheel
  from the PyTorch index first. The hash locks list the PyPI (CUDA) files.

## Agents and orchestration (Gen II, W8)

- **The rules see the plan, not the data.** `validate_plan` reasons on roles,
  declared dataset kinds, step order and each capability's declared argument
  usage. A table declared `kind: "table"` that really is the holdout, or a
  time-ordered table declared without `time_column`, is not recognised; the
  engines' own data checks (held-out guard, temporal refusals) still apply when
  each step runs, but the plan rules cannot be better than the declarations.
- **"Selection" is what the capabilities declare.** `tune`,
  `nested_cross_validate`, `select_then_evaluate` and `select_threshold` count
  as selection steps. Comparing two `cross_validate` steps and picking one by
  hand is a selection the rules cannot see.
- **`HOLDOUT_USED_TWICE` counts steps, not rows.** Two steps reading the final
  holdout are refused even when they compute unrelated things; put every
  holdout measurement in one step or use validation rows.
- **The leakage pre-check is the profiling checks' target-leakage findings.**
  Only a column equal to the target in every row blocks training; the
  heuristic signals are reported for review. A leak recorded after the outcome
  that does not correlate with the target is not found. The check runs on the
  whole table; leakage across folds is measured by `cross_validate` itself.
- **Approvals are integrity records, not signatures.** An approval names the
  plan hash and carries `record_hash`; any change to the plan or the record is
  refused. Anyone holding the file can recompute `record_hash`, so it does not
  prove who approved. Who may approve, and how the file is stored, is the
  caller's decision.
- **Arguments are JSON only.** Callables (a custom `scoring` function, a cancel
  callback), configuration objects (`KitConfig`, preprocessing configuration),
  class weights keyed by labels, an external estimator object and a widened
  skops trust list cannot be set from a plan; they stay at the function
  defaults (listed as `hidden_parameters` with the reason). Use the Python API
  for them.
- **The workspace must exist** for `lifecycle.save_model` (the parent
  directory is not created by the executor; the CLI creates `--workspace`).
  Paths are relative, without `..`, and must resolve inside it.
- **A step that fails ends the run.** Later steps are `skipped`, never run
  with partial inputs; there is no retry and no resume of a run.
- **Results are what each engine's `to_dict()` returns.** Predictions,
  probability tables and arrays are in `RunReport.outputs` (Python) or written
  by the CLI's `--predictions-out`, not in the JSON report. Non-finite numbers
  appear as `null` in the report. Timings (and engine fields ending in
  `seconds`) differ between runs.
- **The JSON Schema checker is a subset.** The generated schemas use a fixed
  set of draft 2020-12 keywords (`aidatasetkit.capabilities.SUPPORTED_KEYWORDS`),
  checked by a small built-in validator; there is no `$ref`, `format` or
  conditional keyword, and no third-party validator is used at run time.
- **Tool names** replace `.` with `__` in capability ids; interfaces with
  stricter naming rules than `[A-Za-z0-9_-]{1,64}` are not covered.
- **No server.** There is no HTTP or tool-server endpoint (GEN2 scope §9); the
  Python API, the CLI and the exported JSON tool definitions are the
  integration surface.

## Interop: records and protocols (Gen II, W9)

- **One records format.** `load_records` reads the sidecar the image, text and
  audio kits share: `schema` `<producer>.records`, `schema_version` major `1`,
  UTF-8 CSV with `,` and `"`, empty cell = missing, `true`/`false`, and the
  optional one-character text-escape mark. Another dialect, another major
  version, a role outside `id/path/target/group/split/feature/qa/meta` or a
  dtype outside `string/float64/int64/bool` is refused, never guessed. Parquet
  records are not read (use the CSV the kits always write). Fields of the
  sidecar this reader does not use (`settings`, `excluded`, the producer's own
  guidance and caveats, `index_fingerprint`) are ignored.
- **The fingerprint proves the pair, not the content.** A matching SHA-256
  means the CSV is the one the sidecar was written with. It does not prove the
  producer computed the features correctly, and anyone can rewrite both files.
- **Files are read whole.** The CSV is read into memory once (default budget
  64 MiB, 1,000,000 rows, 1,000 columns from `KitLimits`); a wide or long export
  needs `limits=KitLimits.for_shape(rows, columns)`. Values are typed by the
  schema, not inferred.
- **Unlabelled and unsplit rows.** `model_frame()` leaves out rows with an
  empty target and `split_frames()` rows with an empty split; both are counted
  in the guidance, never silently. `development_and_holdout()` puts every
  non-holdout split (train, val, ...) in the development rows.
- **A group across two splits refuses the predefined split.** The kits mark
  such groups (`leak`); `split_frames()` raises `AlignmentError` rather than
  score near-identical samples. Cross-validation with the group column still
  works.
- **The leakage pre-check sees the group column as a feature** if it is in the
  frame; use `model_frame(include_group=False)` for it (a group of
  near-duplicates always shares its label). `cross_validate` never uses the
  group column as a feature.
- **Weak descriptor signals are grouped, not removed (D-111).** The grouping
  changes how deterministic-mapping findings on a class target are *reported*;
  it does not test them. "Weak" is defined on the sample at hand (more distinct
  values than classes, repeated values pinning only some classes); on a larger
  sample the same column may become strong or show nothing. A strong
  single-feature signal is always reported per column, but a leak spread thinly
  over many descriptors would be grouped: judge the block with group-aware
  cross-validation and a baseline. Declared blocks are passed explicitly
  (`feature_groups`); `cross_validate` and the trainer do not receive them, so
  inside folds only the many-weak-signals trigger applies. The automatic trigger
  also applies to Gen I tables with at least `leakage_group_min_features` (10)
  such columns that are at least 20% of the features (a behaviour change; set
  `leakage_group_min_features` high to keep one warning per column).
- **Protocols check values, not meaning.** `check_tensor_batch` verifies the
  shape, dtype and one id per sample; it cannot know whether the pixels belong
  to those ids. `flatten_batch` keeps every value and loses the spatial layout
  (an MLP, not a convolutional model; CNNs are out of scope, D-094).
- **Alignment is by exact id.** Ids that differ in case or spacing are
  different samples; samples missing from any modality are left out (counted),
  or refused with `require_complete=True`. Folds over sample ids use
  scikit-learn's `GroupKFold` (balanced by group size, not by class) or a
  seeded `KFold`; a modality that disagrees about a split is reported by
  `check_split_consistency`, never re-split automatically.
- **No adapter for a specific library.** Nothing imports or calls a kit; the
  file and the protocols are the whole contract (GEN2_ARCHITECTURE §8). The
  fixtures in `examples/kit_records/` are synthetic and only mimic the kits'
  output format.

## Gaps found on real data (Gen II, W10)

- **Held-back columns are reported, not encoded for you (D-112).** A
  many-levelled category is still held back by default; the summary, the
  caveats, the warnings and `held_back_features` say which and why.
  `high_cardinality_policy="top_levels"` keeps the 50 most frequent training
  levels and pools the rest: it uses no target statistic, so it cannot learn
  that two rare levels behave alike; target, frequency and hashing encodings
  are not offered.
- **Text that nearly always parses is converted (D-112).** At 95% (missing
  markers aside) the column is parsed and the rest becomes missing. The share
  is measured on the first 1,000 non-missing values of each training fold, so a
  column near 95% may be converted in some folds and held back in others (the
  result names it either way). Ranges (`1915 - 2055`), units and footnote marks
  are not parsed (13-D2 stays open).
- **Markers and codes are reported, not replaced (D-113).** `?`, `-`, `null`,
  `غير معروف`... stay text until the caller passes `na_values` / `--na-values`.
  The sentinel-code test needs an integer column, a code on at least 5 rows and
  0.5% of the values, and a code at least twice the largest ordinary value (or
  -1 with no other negative): a code inside the ordinary range (99 among ages up
  to 110) or a float column is not reported. `--na-values` applies to CSV and
  TSV only.
- **Derived-leak statistics are sampled and limited (D-114).** They run on an
  evenly spaced sample of at most 20,000 rows. The product/ratio test covers
  pairs of strictly positive numeric features (at most 60) against a numeric
  target, in log space: sums, differences of dates stored as text, three-way
  formulas and leaks through a categorical column are not searched.
  `near_perfect_separation` covers two-class targets only. A strong but
  legitimate predictor (|r| >= 0.95) is reported as a warning: the statistic
  cannot tell "known before the outcome" from "recorded after it". Error
  severity rests on the rows at hand; a mapping that holds on a sample may not
  hold on new data, which is exactly why it is reported.
- **Name-only leakage findings are info (D-114).** A column named like a
  post-outcome field with no supporting statistic no longer raises the verdict;
  read the info findings when column names carry meaning.
- **Group detection reads names (D-115).** `auto` groups by a column only when
  its name identifies an entity (`subject`, `patient_id`, any `*_id`...) and its
  values repeat; an unnamed group key (`col_7`) is not found, and a column that
  matches but is not a unit of independence (a `device` shared by everyone) is
  grouped anyway -- pass `strategy=` to override. Dates are named but never
  switch the strategy; day-first text dates (`04-09-2012`) are reported as
  `possible_date_text` (D-121) but never parsed or used as a time column.
- **The chance-duplicate estimate is a floor (D-117).** Shuffling columns
  independently ignores correlation between them, so equal rows of correlated
  answers are more common than estimated; the rule calls duplicates "expected"
  only when the floor reaches half the observed count. It does not compute the
  deduplicated score; the next step says how.
- **Partial periods are warned about, not dropped (D-117).** The cadence is
  the median gap between distinct timestamps; irregular data (gaps inside the
  edge period, a single observation) can be misread. `closed_periods_only=True`
  is still the way to drop the open period. Completeness *inside* a period
  (05-T3) is not checked.

## Gaps closed in Gen II W11

- **Date-pair leaks (D-119).** At most 12 date sources; ISO text, datetime
  columns and `*_year`/`*_month`(/`*_day_of_month`) splits only (a
  day-month-year text date is not a source). Two-class and numeric targets
  only. A pair is reported only when neither date separates the target alone,
  and the finding goes on one real column of the pair: the other is named in
  `date_difference_with`, not flagged.
- **Opt-in metrics (D-120).** `average_precision` and `roc_auc_ovr` are
  computed only when named in `cross_validate(metrics=...)` or
  `evaluate_classification(extra_metrics=...)`; `tune` and `compare_models`
  cannot rank on them yet. Both are undefined when a class is missing from the
  evaluation rows (small folds of a many-class target).
- **Possible dates (D-121).** Only `dd-mm-yyyy` / `mm-dd-yyyy` with `-`, `/` or
  `.` and a four-digit year; two-digit years, month names in text and
  year-first slashes are not recognised. Nothing is parsed.
- **Future years (D-122).** Read against the date the audit runs (next year
  allowed), so the same file can gain the finding later; only columns named
  with `year`.
- **Redundant columns (D-123).** One-to-one pairs must have the same number of
  levels on the whole column (a relabelling with an extra level only where the
  other is missing is missed) and at most 1,000 levels; float columns are not
  tested. Complementary columns need every row to hold exactly one of the two.
- **Noise rules (D-124, D-125).** `zero_values` is silent for a column whose
  most common value is zero; rare levels, URLs, free text and mojibake are
  detected from the first 1,000 values and shapes, with counts and never the
  values. Mojibake detection covers the common Latin-1 sequences only (not
  cp1256 read as UTF-8, which the loader refuses).
- **Still open:** 04-C2 (target encoding), 05-T2 (sub-daily forecasting),
  05-T3 (completeness inside a period), 09-Q5 (drift calibration), 12-R2
  (positives-based gap reliability), 13-D2 (range strings), 09-Q6 / 10-K6
  (redacted labels in key issues), input limits and performance.

## Regression: what is calibrated and what is not (01-F3, D-143)

The audit of a regression target says that its readiness thresholds and leakage
checks were built on classification. This section states, check by check, what
has since been measured on real regression data (experiments 01, 04, 11 and 13
of the examples repository: puzzle step counts, used-car prices, Dubai
property prices and UAE car prices) and what has not.

**Measured on real regression targets (the evidence, not a calibration study):**

- **Models and metrics.** The nine regressors, `mae`/`mse`/`rmse`/`r2`, the
  dummy baseline and the bootstrap intervals ran as documented on all four
  datasets (the baseline R^2 sits near 0, as it should).
- **Derived leaks.** A target that is a product or ratio of two inputs
  (`meter_sale_price` x `procedure_area` = `actual_worth`, 11-A1) is found as
  an error-level `product_or_ratio_of_inputs` (D-114): with the leak, MAE on
  log10 price falls from 0.0669 to 0.0114 and R^2 rises from 0.935 to 0.994.
- **Strong associations.** A deliberate leak (the upper bound of the price
  range, 13-D7) is flagged with `extreme_association`; `overhead_ratio` in
  experiment 01 (Spearman 0.94 with the target) with `strong_association`
  (W10). In experiment 01 the three solution-derived columns cut MAE from 5.05
  to 0.68 (7.5x) and were flagged.
- **Held-back columns.** Many-level and numeric-text columns held back by the
  plan are named in the caveats (D-112); in experiment 13 converting them lifts
  R^2 from 0.03 to 0.84, and in experiment 04 one-hot encoding `model` lowers
  MAE from 1,655 to 1,432.

**Not calibrated for regression:**

- **The readiness verdict and its thresholds.** `leakage_correlation_threshold`
  (0.98), `leakage_association_warning_threshold` (0.95) and
  `leakage_derived_r2_threshold` (0.999) were chosen on classification targets
  and confirmed on the four datasets above, which is evidence of usefulness,
  not a calibration: no false-positive rate has been measured for regression.
- **Name signals.** A column whose name refers to the target is a warning only
  with a supporting correlation; in experiment 01 six such columns stay
  warnings with |r| 0.50-0.91 (D-114, D-127). Whether that correlation band is
  right for regression has not been measured.
- **Outliers.** Tukey fences are reported on the pooled column; the
  class-mixture explanation (D-131) exists only for categorical targets.
- **Drift and monitoring.** The PSI bands (D-133) and the performance check are
  conventions shared with classification; none of the four regression
  experiments exercised them.
- **Intervals of a forecast or a prediction.** Not produced for regression
  models outside the forecasting module.

## Gaps closed in Gen II W12

- **Leakage names (D-127).** Only the target's own name and a fixed list of
  outcome words count; a domain synonym of the target (`price` for `sale_value`)
  is not seen.
- **Dates (D-128, D-129).** One space or `T` between date and time; times need
  seconds. A date column with one invalid value anywhere is not recognised and
  keeps `high_cardinality`.
- **Info floods (D-130).** Grouped in the CLI summary only; the HTML report and
  the Python `QualityReport` still list every finding.
- **Class-mixture outliers (D-131).** Categorical targets only; a regression
  target or an unlabelled mixture is not explained. The finding still asks for
  review.
- **Fairness gaps (D-132).** Only the fairness report applies the positives
  floor; `evaluate_subgroups` still uses rows only.
- **Drift severity (D-133).** The PSI bands are a convention; applying them to
  the median is this library's rule. Composition columns (the set of reporting
  cities) still count as drift, and like-for-like comparisons (same season, per
  city) are left to the caller. Without `feature_importance`, every column
  counts equally, so one very important column far out is only `medium`; the
  `major_share` boundary (0.5) is a stated rule, not a measured one.

- **Friction fixes (D-134..D-137).** `permutation_importance(frame, model)`
  uses one fold of the `cross_validate` plan (groups and time order kept) and
  registered model names only; `profile_segments(frame,
  labels)` aligns labels by position, not by index. Limit refusals suggest a
  value only for the file size.
- **Clear-text labels (D-138).** Opt-in only. The rule (<= 50 levels, <= 40
  characters, not id-like) cannot tell a public category from a rare, personal
  one (a small town in a 30-level column); the person who turns it on decides.

- **Markup in numbers (D-139).** Ranges, footnote/unit suffixes and dash
  placeholders only; prefixes (`$100`), fractions and mixed units in one column
  are not recognised, and nothing is converted. A dash range without spaces
  whose values all have one digit shape (`45-47`) is read as a code, not a
  range; columns that parse as dates are skipped.
- **Sum coverage (D-140).** Only for a regular series (cadence detected or
  declared); an irregular sensor with gaps is treated as event data and gets
  no warning. A gap that spans two periods is counted in the later one.
- **Declared availability (D-141).** Only what the user declares; a
  post-outcome column nobody declares is caught only if a statistic sees it.
  On the facade, a session declaration is applied to another frame only for
  the columns that frame has.
- **Frequency encoding (D-142).** Two levels with the same share become the
  same number; no target or hashing encoding exists.
- **Still open after W12:** 05-T2 (sub-daily forecasting), 02-F4 (a
  scikit-learn behaviour), 06-H6 and 13-D6 (performance). All four are
  addressed in W13 (below); 06-H6 only partly.

## Algorithms added in Gen II W13 (D-144..D-156)

- **Opt-in only (D-144).** The new models are never part of a default
  comparison; you name them.
- **SVM (D-145).** Kernel SVC and SVR refuse more than 50,000 training rows
  (quadratic cost); use `linear_svc` or raise `max_rows` knowingly. The
  calibrated probabilities come from 3 inner folds, so a class needs at least
  3 rows in every training fold. No `NaN` support: the planner imputes.
- **Boosting (D-146).** Defaults (100 trees, learning rate 0.1) are not tuned;
  early stopping is off unless `early_stopping_rounds` is set, and then it
  spends `validation_fraction` of the training fold. Only CatBoost declares
  native categories; XGBoost and LightGBM use one-hot. (XGBoost given codes
  directly fixes them at fit; an unseen code is a missing value.) A class with
  one row is kept out of the early-stopping split. LightGBM in
  deterministic mode with `n_jobs=1` is slower than its default. Results match
  the upstream library at the same seed and version only. A saved boosting
  model holds the third-party booster, which skops cannot vouch for:
  `load_model` refuses it until you pass `trusted=` with the listed types.
- **Sparse linear (D-147).** `selected_features` reads coefficients of the
  *encoded* features (one-hot levels, scaled columns), not raw columns; with
  correlated inputs lasso keeps one of a group arbitrarily.
- **Gaussian mixture (D-148).** BIC is searched over 2..8 components only;
  a single cluster is never proposed. Full covariances need more rows than
  features per component; on wide data use `covariance_type="diag"`. A
  choice on the largest count searched is noted in `selection_note_`
  (experiment 15: 8 of 2..8 on heavy-tailed sales, where the extra
  components describe the tail, not customer groups).
- **Decomposition (D-149).** Numeric columns only (text columns are skipped
  and listed); missing values are median-filled. ICA needs non-Gaussian
  sources and may not converge on Gaussian or one-hot data (a warning, then
  an error under `-W error`). t-SNE is for viewing only (no `transform`, at
  most 20,000 rows, inter-cluster distances meaningless) and is refused as a
  preprocessing step. UMAP output depends on the umap-learn and numba
  versions; it is reproducible only with `n_jobs=1` (the default here).
- **Anomalies (D-150, D-151, D-157).** `+inf`/`-inf` count as missing
  (median-filled) and are listed in `fit_params`. The facade leaves out the
  target, id and post-outcome columns; the function scores what it is given.
  Numeric columns only; an anomaly score says a
  row is unusual, not wrong. Numeric codes (postal codes, IDs) are scored
  like measurements; pass `columns=` (experiment 15). `contamination="auto"` uses scikit-learn's
  offset for Isolation Forest and median + 3 MAD for the autoencoder; neither
  is calibrated to a business rate. The contributing columns are a
  standardised-distance heuristic (Isolation Forest) or per-column
  reconstruction error (autoencoder), not an attribution method. The
  autoencoder is trained on all rows, anomalies included.
- **Cross-validation speed (06-H6, D-152).** Target was 1.3x bare
  scikit-learn on 10k x 561; measured 9.1x after the fixes (bare 8.6 s, kit
  78 s). The remaining time is per-fold profiling, quality inspection and the
  leakage scan on each training fold, which the training-rows-only contract
  requires; not removed. With a model whose own fit dominates (logistic
  regression, 5 subject-grouped folds, experiment 17) the kit takes 116 s
  against 88.7 s for bare scikit-learn: 1.31x. `n_jobs` runs one process (and
  one copy of the frame) per worker; each keeps the parent's BLAS thread count
  so the folds are identical, which means a BLAS-heavy model on few cores gains
  nothing (experiment 17: 154 s with `n_jobs=4` against 134 s sequential on 4
  cores; 55 s before the fix, with two folds differing in the third digit).
  Single-threaded models (trees, boosting with `n_jobs=1`) gain the most.
- **One-hot limit (D-153).** 500 levels per column, fixed; the total width
  over several columns is not limited.
- **Guards on the fitted rows (D-157).** The one-hot limit (500 levels) and the
  SVM row limit (50,000) are evaluated on the rows being fitted. Near a
  threshold, a cross-validation fold (fewer rows, fewer levels) and the full
  `train` can decide differently: a column one-hot encoded in every fold may be
  held back in `train`, and an SVM that ran in CV may be refused in `train`.
- **Sub-daily forecasting (D-154).** Hour and minute only (no seconds); a
  missing slot is refused, not filled; ETS/ARIMA on 600,000 points is slow,
  so resample first where you can. One seasonal period per model.
- **Tuning advice (D-155).** Compares ROC-AUC with linear classifiers only;
  regression gaps get no advice.
- **Thousands separators (D-156).** Comma grouping only (`1,234`); `1.234`
  and `1 234` are not recognised; USDA codes such as `(D)` and `(NA)` count as
  other text, not as missing markers.

## Not implemented

**Text dataset checks (requested, not built).** A downstream consumer asked for
checks specific to text datasets: duplicates after Arabic-aware normalisation
(diacritics, tatweel, alef/yaa/taa-marbuta variants, whitespace), leakage of
near-identical texts across train/test splits, and PII detection in free text.
None of these exists. Registered as request REQ-TEXT-001 in
[AIDATASETKIT_EXECUTION_ROADMAP.md](AIDATASETKIT_EXECUTION_ROADMAP.md); not
scheduled.


Parallel model training,
resampling, automatic class weighting, and automatic model selection of any
kind. Several of these are deliberate product boundaries rather than missing
work. (Feature importance and SHAP arrived in Gen II W3, explicit class weights
in W3, and model persistence in W4; see the sections above.)
