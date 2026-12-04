# R4-A: facade typing (mypy B2, ARCH-004 residual, ARCH-010 in the facade)

The branch is `r4a-candidate`, cut from `a156ea4` (r3-candidate after R1–R3, CI 16/16). It has not been pushed or merged. The final SHA is in the integrator hand-off, not in this file.

Scope: `aidatasetkit/facade/**`, plus the new test `tests/unit/test_r4a_facade_signatures.py`.

## Summary

| Item | Status | Tests (new) |
|---|---|---|
| mypy batch B2 (facade, 24 rows) | FIXED: 24 → 0 | ratchet plus `mypy --config-file mypy-g11.ini aidatasetkit/facade` |
| ARCH-004 residual: `**kwargs` forwarding | FIXED: 39 delegates re-declared | `test_r4a_facade_signatures.py` |
| ARCH-004 residual: `train`/`cluster` typed `Any` | FIXED (`TrainingResult`, `ClusteringResult`) | `test_r4a_facade_signatures.py::test_train_and_cluster_return_their_result_types` |
| ARCH-004 residual: module size | REMAINS: 1929 → 2526 lines; the explicit signatures are the cause | — |
| ARCH-010 inside the facade | nothing to do: the longest function is `_load`, at 84 lines | — |

No new P0 and no new release blocker.

## 1. mypy errors before and after

| | before (`a156ea4`) | after |
|---|---:|---:|
| `aidatasetkit/facade/facade.py`, ratchet config (`pyproject [tool.mypy]`) | 24 | **0** |
| `aidatasetkit/facade`, `mypy-g11.ini` | 7 | **0** |
| whole package, ratchet | 89 | **65** |
| `# type: ignore` in `aidatasetkit/facade` | 4 | **0** |

The full list of the 24 errors before the fix is in `R4_A/mypy_facade_before.out`. By kind:

- 21 were `DataFrame | None` reaching a callee that wants a `DataFrame`: `[arg-type]` ×18, `[index]` ×3.
- 2 were `str | None` passed as `target` or `model` to `ModelComparator.compare` or `ModelTrainer.train`.
- 1 was a plain `str` passed as `status` to `operation_from_mapping`.

The ratchet output after the fix is in `R4_A/mypy_ratchet.out`.

**Fix.**

- `_require(what: _T | None, ...) -> _T` is now generic. Each caller binds the value it checked (`train = self._require(self._train, ...)`) and reads that local instead of the optional attribute. `_require` returns the same object, so nothing is copied.
- `_decide` and `_plan_for_verdict` take the frame as an argument instead of reading `self._train`.
- The failure status is annotated `status: OperationStatus`. That is the `Literal` alias exported by `evidence.run_record`.
- The state attributes now have types: `_training: TrainingResult | None`, `_split: DataSplit | None`, `_trainer: ModelTrainer | None` and `_clustering: ClusteringResult | None`. Before, all four were `Any`. Only `_evaluation` is still `Any`, because `ModelTrainer.evaluate` itself returns `Any`; that belongs to another stream.
- Four `# type: ignore` comments are removed: `verdict`, `select_model`, `train` and `evaluate_final`. No ignore was added, no `cast` was added, no `Any` was widened, and the config is unchanged.

**Behaviour.** Some `_require` calls are new: `target` and `target_profile` in the supervised steps, and `trainer`, `split`, `selected` and `train` in `evaluate` and `evaluate_final`. Each one repeats a prerequisite that an earlier check in the same method already guarantees, and each uses that earlier check's operation and message. None of them can fire on a session built by `__init__` or by `for_analytics`. The supervised paths require a loaded frame first, and an analytics session cannot load one. `select_model` now returns `entry.canonical_name` where it used to return `self._selected`. In that branch the two are equal, by the `if` that leads into it.

## 2. ARCH-004: explicit delegate signatures

Before the fix, 39 public delegates had the form `def x(self, frame, **kwargs: Any)`. Each one now declares the target's parameters, with the same names, kinds, defaults and types, and forwards every parameter by name. The before and after signatures of all 42 classified delegates are in `R4_A/signatures_before_after.out`.

- **Kept `**`** only where the target declares it:
  - `build_multi_dataset_context(..., **sections)` forwards to `build_analytical_context`.
  - `refuse_postgresql(*_args, **_kwargs)` mirrors a target that accepts anything and always raises.
  - `train(**model_params)` and `cluster(model, **model_params)` are estimator parameters, documented as such. They are not delegate forwarding.
- **Narrowed `Any` parameters** on pure delegates to the target's types. This is narrowing, not widening, and it has no runtime effect:
  - `validate_relationship`, `apply_validated_join` and `cross_dataset_aggregate`: `contract` is a `RelationshipContract`, and `limits` is now typed.
  - `export_dashboard_json` takes `Dashboard` and `str | Path`.
  - `profile_segments` and `compare_assigned_segments` take a `SegmentAssignment`.
  - `flatten_records` takes `records: Iterable[Mapping[str, Any]]`.
  - `composite_metric` and `prepare_scoring_inputs` take mappings.
  - `build_dashboard` takes `panels: Sequence[DashboardPanel]`.
- **Runtime imports.** One import was added at module level: `SchemaCompatibilityPolicy`, which is needed for a default value. Its module, `contracts.relationship`, was already imported whenever the facade was. Every other new type is imported only under `TYPE_CHECKING`.
- **Not mirrored, on purpose** (listed in the test as `NOT_MIRRORED`):
  - `transform`: `operation` stays `Any` because the facade refuses a non-`TransformOperation` itself with `SchemaError`. It also does not expose `apply_transform`'s `timeout_seconds` (NEW-R4A-001).
  - `join_tables`: `operation` stays `Any`, for the same reason.
  - `transform_pipeline` calls two targets, the constructor and `.run`, so there is no single signature to mirror.

**Observable difference (invalid calls only).** A missing required argument or an unknown keyword is now a `TypeError` raised by Python at the facade boundary. Before, the facade's frame checks ran first and the target raised the `TypeError` afterwards. So a call that is invalid in both ways at once (a non-DataFrame, plus a missing or unknown keyword) used to raise `SchemaError` and now raises `TypeError`. A call that is invalid in only one way raises the same exception class as before. A valid call passes the same values to the target, because every default equals the target's, and the test pins that. CHANGELOG "R4-A" records this.

`docs/limitations.md` is unchanged: no documented limitation is affected.

## 3. Signature test and oracle

`tests/unit/test_r4a_facade_signatures.py` has 92 tests. Their oracles are the target functions themselves.

- `test_the_facade_declares_the_targets_parameters[...]` (×42) checks that `inspect.signature(facade method)`, minus `self`, has the same parameters as `inspect.signature(target)`, minus the arguments the facade supplies. Parameters are compared as a list of `(name, kind, default)`. The only supplied argument is `profile` in `build_eda_report`.
- `test_the_facade_declares_the_targets_parameter_types[...]` (×42) checks that `typing.get_type_hints` of the facade method equals that of the target, for every parameter the target annotates. The facade's hints are resolved against its `TYPE_CHECKING` imports, using the method `test_r3b_facade.py` already uses.
- `test_every_delegate_is_classified` makes any new public method that imports a library function be listed as either mirrored or not mirrored.
- `test_no_public_method_forwards_bare_keyword_arguments` pins the set of public methods that still take `**`. For the delegates in that set, it checks that the target takes `**` too.
- Behaviour tests compare the facade with a direct call to the target:
  - `detect_trend` with defaults only gives an equal `to_dict()`.
  - `aggregate_by_period` with many non-default arguments gives an identical frame.
  - `categorical_association` gives the same result by keyword and by position.
  - An unknown keyword is still a `TypeError`.
  - `build_analytical_context` still records `redact_values`, both when it is passed and when the default is used.
- Mutation check, done by hand and then reverted:
  - Changing `period_over_period`'s `lag` default from `1` to `2` failed the shape test.
  - Changing `temporal_anomaly_candidates`' `threshold: float = 3.0` to `int = 3` failed the type test. That case is equal by default value and differs only in type.

No existing facade test needed a change to a pinned set. `test_r3b_facade.py` still passes as it was: it checks that delegates return the target's type and that at least 40 delegates are discovered.

## 4. ARCH-010 (functions of 120 lines or more) in the facade

There are none. The longest functions are:

| Function | Lines |
|---|---:|
| `_load` | 84 |
| `prepare` | 71 |
| `evaluate_final` | 66 |
| `compare_models` | 65 |
| `build_analytical_context` | 63 |
| `cluster` | 61 |

None of them was refactored.

## 5. Gates

| Gate | Result |
|---|---|
| `ruff check` on the changed files | clean |
| `scripts/mypy_ratchet.py` | 65 errors; baseline 65; baseline updated with `--update`, and it only shrank |
| `mypy --config-file mypy-g11.ini aidatasetkit/facade` | Success, no issues in 3 files |
| The 23 test files that import the facade, plus the new file, on the reference stack (py3.12, pandas 3.0.5) | **687 passed** (`R4_A/tests_reference.out`) |
| The same files on the minimum stack (py3.11, pandas 2.1.4) | **687 passed** (`R4_A/tests_minimum.out`) |

No evidence golden file is touched: the facade produces none, and no file under `tests/golden*` or `docs/evidence` other than `R4_A/` was changed. The full suite is left to the integrator.

## 6. New findings

- **NEW-R4A-001** (proposed P4, enhancement). `AIDataFacade.transform` does not expose `apply_transform`'s `timeout_seconds`, so a facade user cannot set a per-call deadline. To reproduce, compare `inspect.signature(AIDataFacade.transform)` with `inspect.signature(aidatasetkit.transform.apply_transform)`. Adding the parameter would be an API addition, which is outside R4-A's "no behaviour change" scope. It is left as is and recorded in `NOT_MIRRORED`.

## 7. Residuals

- ARCH-004 module size: 2526 lines (1929 before R4-A, 1784 at the audit). The growth is the explicit signatures, which ARCH-004 asked for. Splitting the delegates into a mixin, or into per-domain modules, is a structural refactor. It was not asked for here and should be planned separately.
- `evaluate()` and `evaluation` are still typed `Any`, because `ModelTrainer.evaluate` returns `Any`. That is in the training package, which another stream owns.
- `scripts/mypy_baseline.txt` will conflict with R4-B and R4-C. This is expected, and the integrator regenerates it.
