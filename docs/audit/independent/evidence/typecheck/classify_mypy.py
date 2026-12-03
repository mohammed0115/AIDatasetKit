"""Build mypy_reconciliation.csv from mypy_raw.out (this folder) and the internal register table.
Independent class rules are keyed by register row number n (mypy output order; alignment asserted below).
Run from this folder: $PY -I classify_mypy.py > classify_mypy.out"""
import csv, re, collections, pathlib
HERE = pathlib.Path(__file__).resolve().parent
REG = HERE.parents[2] / "TECHNICAL_DEBT_REGISTER.md"
raw = [l.rstrip("\n") for l in open(HERE / "mypy_raw.out") if ": error:" in l]
reg = [l for l in open(REG) if re.match(r"\| \d+ \| `", l)]
assert len(raw) == len(reg) == 112
IMAP = {"FD": "FUNCTIONAL_DEFECT", "IA": "INCORRECT_ANNOTATION", "TP": "THIRD_PARTY_STUB_MISMATCH",
        "AC": "API_CONTRACT_AMBIGUITY", "MR": "MAINTAINABILITY_RISK", "SFD": "SUSPECTED_FUNCTIONAL_DEFECT"}
def rng(a, b): return set(range(a, b + 1))
# (rows, independent_class, runtime, public_api, security, maintenance, overlaps, remediation, acceptable_residual, evidence)
G = [
 (rng(2, 5) | rng(7, 10), "functional", "HIGH: over-limit YAML/XML raises builtin TypeError, not RecordLimitError", "YES: load_table error contract (G1-10/G1-11/G1-26)", "LOW: refusal still happens; facade records it as failed not refused (facade.py:885), limit fields lost from evidence", "LOW", "TD-MYPY-002",
  "Pass limit_name/configured_limit/observed_value/input_kind as the JSON reader does; fix YAML off-by-one (TD-MYPY-003) in the same change", "NO", "probe_td002_td003_record_limit"),
 ({13}, "functional", "HIGH: post-merge guard is reachable (estimator under-counts bool-vs-int keys); legitimate 5-row joins refused as max_rows; configured_limit=None when max_rows unset", "YES: apply_join/apply_validated_join refusal contract (G3-11/G7-01)", "MEDIUM: pre-merge projected-size guard bypassed, n*n rows materialised before refusal (join-explosion protection)", "LOW", "NEW-TYPE-001",
  "Make _estimate_join_rows count with the same equality pandas merge uses (or refuse bool-vs-non-bool keys in _check_key_dtypes); give the post-merge guard its own limit name and an int configured value", "NO", "probe_new_type_001_join_bool_int; probe_new_type_001_projection_bypass; probe_join_guard_fuzz"),
 ({26}, "functional", "MEDIUM: limitations serialised as one-character list; extra section omitted under budget", "YES: AnalyticalContext.to_dict (G9-01/G9-02)", "NONE", "LOW", "TD-MYPY-004",
  "Add the trailing comma (1-tuple); ContextSection.__post_init__ rejects bare str", "NO", "probe_td004_context_limitations"),
 ({71}, "functional", "MEDIUM: +/-inf inputs give nan/inf changes labelled valid; non-numeric gives builtin ValueError", "YES: percentage_change/absolute_change status (G5-02/G5-03)", "NONE", "LOW", "TD-MYPY-005",
  "Single math.isfinite check -> STATUS_UNDEFINED_NONFINITE; conversion helper raising ValidationError; delete dead is_number guard", "NO", "probe_td005_trends_nonfinite"),
 ({86}, "functional", "LOW: method='ordinal' (advertised in Literal) raises builtin KeyError", "YES: percentile_ranks signature (G6-09)", "NONE", "LOW", "TD-MYPY-006",
  "Map 'ordinal'->'first'; validate method and raise ValidationError", "NO", "probe_td006_percentile_ordinal"),
 ({11}, "suspected functional", "NONE on 3.12+; on CPython 3.11 (declared supported) DEFENSIVE/TRUSTED_SCHEMA=0/no-load-extension hardening is silently skipped (not reproduced: no 3.11 interpreter)", "NO", "LOW-MEDIUM: SECURITY_REVIEW C3 states the hardening unconditionally", "LOW", "",
  "sys.version_info >= (3, 12) gate so mypy narrows; disclose the 3.11 floor (mode=ro + query_only) in limitations/SECURITY_REVIEW; run the sqlite security test on 3.11 CI", "NO", "probe_nondefect_sanity R11"),
 ({51}, "contract", "NONE: create('dbscan') returns DBSCAN without predict; documented in ModelStrategy.build", "YES: ModelFactory.create annotated -> Estimator but may return a Fittable", "NONE", "MEDIUM", "",
  "Return Fittable, or @overload on task so supervised tasks return Estimator", "NO", "probe_nondefect_sanity R8"),
 ({83}, "annotation", "NONE: supervised path refuses clustering models before build (IncompatibleModelError)", "LOW: TrainingResult.estimator field type", "NONE", "LOW", "",
  "SupervisedModelStrategy.build -> Estimator, or isinstance check raising TrainingError", "YES", "probe_nondefect_sanity R9"),
 ({84}, "maintainability", "NONE: predict guarded by supports_out_of_sample_assignment (TrainingError for dbscan)", "NO", "NONE", "LOW", "",
  "isinstance(self.estimator, Estimator) narrowing inside the guard", "YES", "probe_nondefect_sanity R9b"),
 ({85}, "annotation", "NONE", "LOW: ModelStrategy.validate_for narrower than ModelCapabilities.validate_for", "NONE", "LOW", "",
  "Widen ModelStrategy.validate_for to TargetProfile | None", "YES", "source review clustering.py:312"),
 ({1}, "maintainability", "NONE: ExpectedType(None) -> ValueError -> ValidationError", "NO", "NONE", "LOW", "",
  "isinstance(type_raw, str) check before ExpectedType()", "YES", "probe_nondefect_sanity R1"),
 ({6}, "annotation", "NONE", "NO", "NONE", "LOW", "", "records: list[Mapping[str, Any]]", "YES", "source review"),
 ({12}, "annotation", "NONE", "NO", "NONE", "LOW", "", "limitations: tuple[str, ...]", "YES", "source review"),
 ({14}, "stub", "NONE: asi8 present at runtime (pandas 3.0.5)", "NO", "NONE", "LOW", "", "series.array.view('i8') or to_numpy('int64') (stub-visible)", "YES", "probe_nondefect_sanity R2"),
 ({15, 16}, "stub", "NONE: unit validated against _SUPPORTED_UNITS before use", "NO", "NONE", "LOW", "", "DatetimeUnit Literal + narrowing helper after validation", "YES", "source review datetime.py:29-34"),
 (rng(17, 19), "annotation", "NONE: slot works, pickle round-trip OK", "NO", "NONE", "LOW", "", "Class-level _data: dict[str, Any] declaration", "YES", "probe_nondefect_sanity R3"),
 (rng(20, 22), "maintainability", "NONE: correlated-None invariant enforced at types.py:337 and :366-367", "NO", "NONE", "MEDIUM: breaks silently if checks are reordered", "", "if minimum is not None and maximum is not None (same for spacing)", "YES", "probe_nondefect_sanity R6"),
 ({23}, "stub", "NONE: duplicate labels refused with SchemaError before filter", "NO", "NONE", "LOW", "", "series: pd.Series local after duplicate-label precondition", "YES", "probe_nondefect_sanity R7"),
 ({24}, "annotation", "NONE", "NO", "NONE", "LOW", "", "ChartIdentity alias for the set element type", "YES", "source review"),
 ({25}, "annotation", "NONE", "NO", "NONE", "LOW", "", "mappings: dict[Hashable, Mapping[Any, Any]]", "YES", "source review"),
 ({27}, "maintainability", "NONE", "NO", "NONE", "LOW", "", "Distinct names per branch", "YES", "source review target.py:206-212"),
 ({28}, "stub", "NONE: empty input refused by EmptyDataError at construction", "NO", "NONE", "LOW", "", "int(np.max(counts)) / typed counts", "YES", "probe_nondefect_sanity R5"),
 (rng(29, 32), "stub", "NONE", "NO", "NONE", "LOW", "", "Typed mask / explicit key unpacking from tally.items()", "YES", "source review preparation.py:362,404"),
 (rng(33, 36), "maintainability", "NONE: handlers resolve to the patched functions", "NO", "NONE", "MEDIUM: monkey-patching + wrong ignore code; import-order coupling", "", "Move _prepare_line/_prepare_time_series into ChartPreparer; drop patching and ignores", "YES", "probe_nondefect_sanity R10"),
 ({37}, "annotation", "NONE", "NO", "NONE", "LOW", "", "evidence: dict[str, Any]", "YES", "source review"),
 (rng(38, 40), "maintainability", "NONE: has_spread implies summary is not None (candidates.py:368-371)", "NO", "NONE", "LOW", "", "elif summary is not None and has_spread", "YES", "source review"),
 ({41}, "annotation", "NONE", "NO", "NONE", "LOW", "", "mapping: dict[Hashable, str]", "YES", "source review"),
 (rng(42, 46), "maintainability", "NONE: LoadMetadata and IngestionEvidence field sets are identical; build succeeds", "NO", "NONE", "MEDIUM: schemas coupled by key name; rename fails only at runtime", "", "Explicit keyword construction of IngestionEvidence", "YES", "probe_nondefect_sanity R4/R4b"),
 ({47}, "annotation", "NONE: _dominant returns None only for None input, not reachable here", "NO", "NONE", "LOW", "", "@overload on _dominant or a local assert", "YES", "source review builder.py:484-497"),
 ({48}, "maintainability", "NONE", "NO", "NONE", "LOW", "", "out_list / out_map", "YES", "source review"),
 ({49, 50}, "maintainability", "NONE", "NO", "NONE", "LOW", "", "join_result / transform_result locals", "YES", "source review"),
 (rng(52, 67), "annotation", "NONE", "NO", "NONE", "LOW", "", "TypedDict or factory for the forest capability kwargs", "YES", "source review"),
 (rng(68, 70), "annotation", "NONE", "NO", "NONE", "LOW", "", "Iterable[tuple[Any, pd.DataFrame]] annotation before the branch", "YES", "source review signals.py:182-186"),
 (rng(72, 82), "maintainability", "NONE beyond TD-MYPY-005: knock-on of the dead is_number TypeGuard; arithmetic is on floats", "NO", "NONE", "LOW", "TD-MYPY-005", "Removed by the TD-MYPY-005 fix", "YES", "probe_td005_trends_nonfinite"),
 ({87}, "annotation", "NONE", "NO", "NONE", "LOW", "", "schema_violations: tuple[RelationshipViolation, ...] = ()", "YES", "source review"),
 ({88}, "annotation", "NONE: None values filtered at comparison.py:195", "NO", "NONE", "LOW", "", "New name typed list[tuple[ModelOutcome, float]]", "YES", "source review"),
 ({89}, "annotation", "NONE", "NO", "NONE", "LOW", "", "status: Literal['failed', 'refused']", "YES", "source review facade.py:885"),
 (rng(90, 112), "maintainability", "NONE: every public step raises WorkflowStateError when unset (56 calls, 0 raw errors)", "NO", "NONE", "LOW", "", "Generic _require(what: T | None) -> T and bind the returned local", "YES", "probe_facade_optional_guards"),
]
rule = {}
for rows, *rest in G:
    for n in rows:
        assert n not in rule, n; rule[n] = rest
assert set(rule) == set(range(1, 113)), sorted(set(range(1, 113)) - set(rule))
out = open(HERE / "mypy_reconciliation.csv", "w", newline="")
w = csv.writer(out)
w.writerow(["id", "file", "line", "code", "message", "internal_class", "independent_class", "runtime_correctness_impact",
            "public_api_impact", "security_impact", "maintenance_impact", "overlaps_finding", "required_remediation",
            "acceptable_residual", "evidence"])
ic = collections.Counter(); xc = collections.Counter(); moved = []
for n, (r, g) in enumerate(zip(raw, reg), 1):
    m = re.match(r"(?P<f>[^:]+):(?P<l>\d+): error: (?P<msg>.*?)\s+\[(?P<c>[a-z-]+)\]$", r)
    internal = IMAP[re.split(r"(?<!\\)\|", g)[5].strip()]
    cls, rt, api, sec, mnt, ov, rem, acc, ev = rule[n]
    ic[internal] += 1; xc[cls] += 1
    short = {"FUNCTIONAL_DEFECT": "functional", "INCORRECT_ANNOTATION": "annotation", "THIRD_PARTY_STUB_MISMATCH": "stub",
             "API_CONTRACT_AMBIGUITY": "contract", "MAINTAINABILITY_RISK": "maintainability"}[internal]
    if short != cls: moved.append((n, m["f"], m["l"], internal, cls))
    w.writerow([f"MYPY-{n:03d}", m["f"], m["l"], m["c"], m["msg"], internal, cls, rt, api, sec, mnt, ov, rem, acc, ev])
out.close()
print("internal:", dict(ic)); print("independent:", dict(xc))
print("files:", len({r.split(':')[0] for r in raw}))
print("reclassified:"); [print("  ", *x) for x in moved]
