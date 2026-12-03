"""Builds TECHNICAL_DEBT_CLASSIFICATION.md from mypy_full.txt + a per-location rule table."""
import re, collections, pathlib, sys
S = pathlib.Path(__file__).resolve().parent.parent
FD, SFD, IA, TP, AC, MR = ("FUNCTIONAL_DEFECT", "SUSPECTED_FUNCTIONAL_DEFECT", "INCORRECT_ANNOTATION",
                          "THIRD_PARTY_STUB_MISMATCH", "API_CONTRACT_AMBIGUITY", "MAINTAINABILITY_RISK")
# (file suffix, line) -> (category, rationale, fix, risk)
R = {}
def r(f, lines, cat, why, fix, risk):
    for l in (lines if isinstance(lines, (list, tuple)) else [lines]):
        R[(f, l)] = (cat, why, fix, risk)

r("contracts/loader.py", 145, MR, "`ExpectedType(None)` relies on Enum raising ValueError, which the loader catches and re-raises as ValidationError (verified: probe_sanity.py).", "Check `isinstance(type_raw, str)` before `ExpectedType(type_raw)` and raise the same ValidationError.", "low")
r("ingestion/yaml_table.py", 77, FD, "TD-MYPY-002: RecordLimitError raised without its 4 required keyword args; the refusal becomes a raw TypeError (reproduced).", "Pass limit_name='max_records', configured_limit, observed_value, input_kind (mirror the JSON reader).", "low")
r("ingestion/yaml_table.py", 111, IA, "`records` declared `list[dict]` but returned as `list[Mapping]`; list invariance only, runtime fine.", "Annotate `records: list[Mapping[str, Any]]` (or return `Sequence`) and keep `current: dict`.", "low")
r("ingestion/xml_table.py", 60, FD, "TD-MYPY-002: same missing-kwargs RecordLimitError; XML over max_records raises TypeError (reproduced).", "Pass the 4 required keyword args.", "low")
r("ingestion/sqlite.py", 115, MR, "`Connection.setconfig` is 3.12+; mypy targets 3.11. Guarded by `callable(getattr(...))`, but on 3.11 the DEFENSIVE/TRUSTED_SCHEMA hardening is silently skipped.", "Gate with `if sys.version_info >= (3, 12):` so mypy narrows; keep mode=ro + query_only as the 3.11 floor.", "low")
r("contracts/relationship.py", 603, IA, "`limitations` inferred as fixed 2-tuple from its literal; appending widens it. Runtime fine.", "Annotate `limitations: tuple[str, ...] = (...)`.", "low")
r("transform/join.py", 223, AC, "Post-merge sanity guard reports `limit_name='max_rows'` and passes `configured_limit=None` when max_rows is unset; guard not reached in probes (estimator exact on tested key types).", "Use a dedicated limit name (e.g. 'projected_rows') and `configured_limit=projected`; or widen the exception field to `int | None` explicitly.", "low")
r("profiling/datetime.py", 39, TP, "`DatetimeArray.asi8` exists at runtime (verified) but is absent from pandas-stubs.", "Use `series.array.view('i8')` / `series.to_numpy(dtype='int64')` (stub-visible) or a typed local helper.", "low")
r("profiling/datetime.py", [87, 102], TP, "Stubs require a unit Literal; the code passes a `str` validated against `_SUPPORTED_UNITS` first.", "Define `DatetimeUnit = Literal['s','ms','us','ns']` and narrow once after validation (typed guard / cast).", "low")
r("preprocessing/types.py", [56, 62, 65], IA, "`__slots__ = ('_data',)` with `object.__setattr__` gives mypy no attribute declaration; runtime + pickling fine (verified).", "Add class-level `_data: dict[str, Any]` annotation and parametrize `Mapping[str, Any]`.", "low")
r("evidence/types.py", [347, 351, 368], MR, "Correlated-None invariant (`(min is None) != (max is None)` checked earlier) is invisible to mypy; runtime safe today, breaks silently if the earlier check is reordered.", "Restructure as `if minimum is not None and maximum is not None:` (and same for spacing).", "low")
r("transform/operations.py", 186, TP, "`pred['column']` is `Any`, so `frame[column]` resolves to the stubs' DataFrame overload; executor rejects duplicate labels so it is always a Series at runtime.", "Annotate `series: pd.Series = frame[column]` after the duplicate-label precondition (or `cast`).", "low")
r("visualization/redundancy.py", 64, IA, "`seen_identities` annotated with the old identity shape; `ChartSpec.identity()` now returns typed-label pairs.", "Annotate `set[tuple[str, tuple[tuple[str, str], ...]]]` (or a `ChartIdentity` alias).", "low")
r("preprocessing/builder.py", 666, IA, "`mappings` inferred `dict[str, ...]`; parameter is `Mapping[Hashable, ...]` and dict keys are invariant.", "Annotate `mappings: dict[Hashable, Mapping[Any, Any]] = {}`.", "low")
r("evidence/context_builder.py", 211, FD, "TD-MYPY-004: a bare `str` is passed as `limitations`; serialized as a list of characters and inflates size, causing an extra section omission (reproduced).", "Wrap in a 1-tuple: `limitations=(f'...',)`.", "low")
r("preprocessing/target.py", 212, MR, "Name `offenders` reused for an ndarray and then a list in sibling branches; runtime fine.", "Use distinct names (`nonfinite_offenders`, `fractional_offenders`).", "low")
r("statistics/engine.py", 189, TP, "numpy stubs' `ndarray.max` overloads reject the zero-arg call on an untyped array; `counts` is never empty (EmptyDataError raised at construction, verified).", "`int(np.max(counts))` or annotate `counts: npt.NDArray[np.intp]`.", "low")
r("visualization/preparation.py", [363, 404, 405], TP, "pandas-stubs: boolean-Series `.loc` key / MultiIndex groupby keys typed `Hashable`; runtime keys are tuples of two levels.", "Iterate `tally.items()` with `key` then `label_value, class_value = cast(tuple[Hashable, Hashable], key)`; use `.loc[mask.to_numpy(), col]` or a typed mask.", "low")
r("visualization/preparation.py", [751, 752, 760, 761], MR, "Methods monkey-patched onto `ChartPreparer` after class creation; the existing `type: ignore[method-assign]` has the wrong code, and `_HANDLERS` depends on module execution order.", "Move `_prepare_line` / `_prepare_time_series` into the class body; remove the patching and the ignores.", "med")
r("visualization/candidates.py", 348, IA, "`evidence` dict literal inferred `dict[str, int | str]`; adding a float is valid at runtime.", "Annotate `evidence: dict[str, Any]`.", "low")
r("visualization/candidates.py", 411, MR, "`summary` non-None proven via the `has_spread` boolean, which mypy cannot track; runtime safe.", "Inline the check: `elif summary is not None and has_spread:` or bind a narrowed local.", "low")
r("preprocessing/plan.py", 607, IA, "`mapping` inferred `dict[str, str]` from comprehension; field is `Mapping[Hashable, str]` (invariant key).", "Annotate `mapping: dict[Hashable, str]`.", "low")
r("evidence/builder.py", 421, MR, "`IngestionEvidence(**{...metadata.to_dict()...})` couples two schemas by key name with no typing; works today (fields match, verified) but a renamed field breaks only at runtime.", "Construct `IngestionEvidence` with explicit keyword arguments from `LoadMetadata` attributes.", "med")
r("evidence/builder.py", 570, IA, "`_dominant` returns `str | None` but is non-None for the non-None str/number reached here.", "Add `@overload`s to `_dominant` (non-None in -> str) or a local `assert digest is not None`.", "low")
r("evidence/builder.py", 579, MR, "Name `out` reused as list then dict in sibling branches; runtime fine.", "Use `out_list` / `out_map`.", "low")
r("transform/lineage.py", [135, 136], MR, "`result` rebound from JoinResult to TransformResult across branches; runtime fine, type drift invites wrong-helper calls.", "Use `join_result` / `transform_result` locals.", "low")
r("models/factory.py", 97, AC, "Public `ModelFactory.create` is annotated `-> Estimator` (has `predict`) but returns `DBSCAN` etc. without `predict` (verified: `create('dbscan')` -> no predict).", "Return `Fittable` from `create`, or add a supervised-only overload returning `Estimator` keyed on `task`.", "med")
r("models/regression/forest.py", [114, 133], IA, "`_FOREST_CAPABILITIES = dict(...)` is inferred `dict[str, object]`; `**`-splat loses field types. Runtime fine.", "Make it a `TypedDict` or a `functools.partial(ModelCapabilities, ...)` / small factory function.", "low")
r("models/classification/forest.py", [106, 125], IA, "Same untyped capabilities dict splatted into `ModelCapabilities`.", "As regression/forest.py.", "low")
r("trends/signals.py", [186, 295, 396], IA, "Variable bound to `DataFrameGroupBy` in one branch and a list of `(key, frame)` pairs in the other; iteration protocol identical at runtime.", "Annotate as `Iterable[tuple[Any, pd.DataFrame]]` before the branch.", "low")
r("trends/compare.py", 499, FD, "TD-MYPY-005: after `float()`, the `is_number` guard is dead and the 'non-finite' guard is NaN-only; +/-inf yields NaN/inf changes labelled 'valid' (reproduced).", "Replace both guards with `math.isfinite(base) and math.isfinite(comp)` -> STATUS_UNDEFINED_NONFINITE; convert via a helper that raises ValidationError on non-numeric.", "low")
r("trends/compare.py", [509, 513, 514, 521, 523, 525, 526], MR, "Knock-on of the dead `is_number` TypeGuard narrowing `float` to `Number | np.number`; arithmetic is on floats at runtime. Disappears with the TD-MYPY-005 fix.", "Remove the dead `is_number` guard (TD-MYPY-005).", "low")
r("training/trainer.py", 280, IA, "`ModelStrategy.build` is typed `Fittable`; the supervised path (target validated) always yields an Estimator.", "Narrow via a `SupervisedModelStrategy.build -> Estimator` subtype or a runtime `isinstance(estimator, Estimator)` check with a TrainingError.", "low")
r("training/clustering.py", 179, MR, "`predict` called on a `Fittable`, guarded by `supports_out_of_sample_assignment`; guard is a capability flag, not a type.", "Narrow with `isinstance(self.estimator, Estimator)` (runtime_checkable) inside the guard.", "low")
r("training/clustering.py", 312, IA, "`ModelStrategy.validate_for(target: TargetProfile)` is narrower than the delegate `ModelCapabilities.validate_for(TargetProfile | None)` which documents None.", "Widen `ModelStrategy.validate_for` to `TargetProfile | None`.", "low")
r("segmentation/api.py", 307, FD, "TD-MYPY-006: public Literal advertises method='ordinal', which pandas does not support; raises raw KeyError (reproduced).", "Map 'ordinal' -> 'first' (scipy semantics) or drop it from the Literal; validate `method` and raise ValidationError.", "low")
r("trends/cross_dataset_compare.py", 85, IA, "`schema_violations = ()` inferred `tuple[()]`.", "Annotate `schema_violations: tuple[RelationshipViolation, ...] = ()`.", "low")
r("training/comparison.py", 201, IA, "List rebound after a `value is not None` filter keeps the `float | None` element type; runtime has no None.", "Bind the filtered list to a new name annotated `list[tuple[ModelOutcome, float]]`.", "low")
r("facade/facade.py", 889, IA, "`status` inferred `str` from a conditional of two literals; target is a Literal.", "Annotate `status: Literal['failed', 'refused']`.", "low")
FAC = [1059, 1096, 1126, 1161, 1181, 1262, 1263, 1266, 1268, 1278, 1328, 1329, 1436, 1441, 1442, 1443, 1539, 1540, 1609, 1702, 1749, 1751]
r("facade/facade.py", FAC, MR, "Workflow-state guard `self._require(self._x, ...)` discards its narrowed return, so mypy still sees `Optional`; every path verified to raise WorkflowStateError when unset (probe_facade_guards.py).", "Make `_require` generic (`def _require(self, what: T | None, ...) -> T`) and use the returned local (`train = self._require(self._train, ...)`).", "low")

rows = []
for line in (S / "mypy_full.txt").read_text().splitlines():
    m = re.match(r"(aidatasetkit/\S+?):(\d+): error: (.*)  \[([\w-]+)\]$", line)
    if not m: continue
    f, l, msg, code = m.group(1), int(m.group(2)), m.group(3), m.group(4)
    key = next(k for k in R if f.endswith(k[0]) and k[1] == l)
    rows.append((f, l, code, msg, *R[key]))
assert len(rows) == 112, len(rows)
pathlib.Path(sys.argv[1]).write_text("\n".join("\t".join(map(str, x)) for x in rows))
cat_count = collections.Counter(x[4] for x in rows)
print(cat_count)
