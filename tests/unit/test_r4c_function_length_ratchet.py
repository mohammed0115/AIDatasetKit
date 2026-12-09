"""ARCH-010 (R4-C): a ratchet on function length.

Length is measured as the audit measured it: from the ``def`` line to the last
line of the body (``end_lineno - lineno + 1``), docstring included, decorators
excluded. Every function in ``aidatasetkit`` must be shorter than
``LIMIT`` lines, except those listed in ``KNOWN_LONG``, which may shrink but
never grow. A listed function that is now under the limit, or gone, must be
removed from the list, so it only ever gets shorter.

R4-C split two of the 21 functions found at the start of R4
(``profiling.checks.check_multicollinearity`` and
``benchmark.harness.measure_callable``); the 19 below are the residual.
"""

from __future__ import annotations

import ast
from pathlib import Path

import aidatasetkit

PACKAGE_ROOT = Path(aidatasetkit.__file__).parent
LIMIT = 120

#: Qualified name -> length in lines when the ratchet was set (R4-C).
KNOWN_LONG: dict[str, int] = {
    "contracts/relationship.py::validate_relationship": 341,
    "trends/aggregate.py::aggregate_by_period": 288,
    "trends/forecast.py::backtest_forecast": 274,
    "evidence/context_builder.py::build_analytical_context": 246,
    "transform/cross_dataset.py::cross_dataset_aggregate": 237,
    "ingestion/loader.py::_from_file": 236,
    "cli/main.py::_audit": 229,
    "cli/main.py::build_parser": 170,
    "contracts/discovery.py::discover_relationships": 179,
    "trends/signals.py::seasonality_indicators": 166,
    "profiling/chunked.py::_scan": 164,
    "trends/segment_compare.py::compare_segments": 161,
    "trends/signals.py::detect_trend": 156,
    "trends/dataset_compare.py::compare_datasets": 138,
    "trends/signals.py::temporal_anomaly_candidates": 137,
    "evaluation/metrics.py::evaluate_clustering": 135,
    "contracts/validator.py::check_schema_contract": 133,
    "transform/join.py::apply_join": 129,
    "transform/multivalue.py::split_multi_value": 127,
}


def _function_lengths() -> dict[str, int]:
    lengths: dict[str, int] = {}
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        relative = path.relative_to(PACKAGE_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

        def visit(node: ast.AST, prefix: str) -> None:
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    name = f"{relative}::{prefix}{child.name}"
                    assert child.end_lineno is not None
                    # Same-named overloads or redefinitions: keep the longest.
                    length = child.end_lineno - child.lineno + 1
                    lengths[name] = max(length, lengths.get(name, 0))
                    visit(child, f"{prefix}{child.name}.")
                elif isinstance(child, ast.ClassDef):
                    visit(child, f"{prefix}{child.name}.")

        visit(tree, "")
    return lengths


def test_no_unlisted_function_reaches_the_limit() -> None:
    too_long = {
        name: length
        for name, length in _function_lengths().items()
        if length >= LIMIT and name not in KNOWN_LONG
    }
    assert not too_long, (
        f"Functions of {LIMIT}+ lines (split them; do not add them to KNOWN_LONG): "
        f"{sorted(too_long.items())}"
    )


def test_listed_functions_never_grow() -> None:
    lengths = _function_lengths()
    grown = {
        name: (KNOWN_LONG[name], lengths[name])
        for name in KNOWN_LONG
        if name in lengths and lengths[name] > KNOWN_LONG[name]
    }
    assert not grown, f"Grew past their recorded length (recorded, now): {grown}"


def test_the_list_only_names_functions_that_are_still_long() -> None:
    lengths = _function_lengths()
    stale = sorted(name for name in KNOWN_LONG if lengths.get(name, 0) < LIMIT)
    assert not stale, f"No longer {LIMIT}+ lines (or gone); remove from KNOWN_LONG: {stale}"


# --------------------------------------------------------------------------- #
# The two splits change no result.
# --------------------------------------------------------------------------- #


def _old_vif_arithmetic(matrix, position, minimum):  # noqa: ANN001
    """Verbatim loop body of the pre-R4-C check_multicollinearity (a156ea4)."""
    import numpy as np

    target_values = matrix[:, position]
    predictors = np.delete(matrix, position, axis=1)
    design = np.column_stack([np.ones(len(predictors)), predictors])
    coefficients, _, _, _ = np.linalg.lstsq(design, target_values, rcond=None)
    residuals = target_values - design @ coefficients
    total_variance = float(np.sum((target_values - target_values.mean()) ** 2))
    if not np.isfinite(total_variance) or total_variance == 0.0:
        return None
    unexplained = float(np.sum(residuals**2)) / total_variance
    if not np.isfinite(unexplained):
        return None
    r_squared = min(max(1.0 - unexplained, 0.0), 1.0)
    vif = 1.0 / max(1.0 - r_squared, minimum)
    return r_squared, vif


def test_variance_inflation_split_is_bit_identical() -> None:
    import numpy as np

    from aidatasetkit.profiling import checks

    rng = np.random.default_rng(20261204)
    measured = 0
    for trial in range(12):
        n = 40 + 7 * trial
        a = rng.normal(size=n)
        b = rng.normal(size=n)
        raw = np.column_stack(
            [
                a,
                b,
                a + b + rng.normal(scale=10.0 ** -(trial % 6), size=n),
                3.0 * a - 2.0 * b if trial % 2 else rng.normal(size=n),
                rng.integers(0, 5, size=n).astype(float),
                np.zeros(n) if trial == 3 else rng.normal(size=n),  # zero variance once
            ]
        )
        matrix = checks._centred_and_bounded(raw)
        for position in range(matrix.shape[1]):
            got = checks._variance_inflation(matrix, position)
            expected = _old_vif_arithmetic(matrix, position, checks._MIN_UNEXPLAINED_VARIANCE)
            assert got == expected  # exact equality, not approx
            measured += got is not None
    assert measured > 0


def test_multicollinearity_findings_on_a_collinear_frame() -> None:
    import numpy as np
    import pandas as pd

    from aidatasetkit.core.config import KitConfig
    from aidatasetkit.profiling import DataProfiler, checks
    from aidatasetkit.profiling.context import QualityContext

    rng = np.random.default_rng(7)
    a = rng.normal(size=200)
    b = rng.normal(size=200)
    frame = pd.DataFrame({"a": a, "b": b, "c": a + b + rng.normal(scale=1e-3, size=200)})
    config = KitConfig()
    context = QualityContext(profile=DataProfiler(config).profile(frame), config=config)
    issues = checks.check_multicollinearity(frame, context)
    assert {issue.column for issue in issues} == {"a", "b", "c"}
    for issue in issues:
        assert issue.details["vif"] >= config.multicollinearity_vif_threshold
        assert issue.recommendation.startswith("High collinearity does not hurt")


def test_measure_callable_still_records_a_successful_run() -> None:
    from aidatasetkit.benchmark.harness import measure_callable

    result = measure_callable(
        "r4c_ratchet_probe",
        lambda: sum(range(1000)),
        digest_fn=str,
        repeats=3,
        trace_python_allocations=True,
    )
    assert result.status == "success"
    assert len(result.warm_seconds) == 3
    assert result.median_seconds is not None
    assert result.min_seconds <= result.median_seconds <= result.max_seconds
    assert result.digest == "499500"
    assert result.deterministic is True
    assert result.tracemalloc_peak_bytes is not None
    undigested = measure_callable("r4c_ratchet_probe_2", lambda: 1, repeats=2)
    assert undigested.status == "success"
    assert undigested.deterministic is None
    assert undigested.digest is None
