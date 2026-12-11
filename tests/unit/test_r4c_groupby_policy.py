"""ARCH-009 (R4-C): the ``.groupby`` reductions are assessed, not merged.

The audit found grouped reductions in 11 runtime files and proposed one
reduction kernel. They are not consolidated: the sites do different things
(``size`` for key cardinality, per-group iteration, rolling windows, ``any``,
named aggregation) with deliberately different null-key and ordering policies,
and the result divergence between paths is numeric-domain scope (NEW-CAP-003,
fixed in R2 by ``observed=True``). Merging them would change no answer this
finding is about and would risk the ones it is not.

What this test pins instead is the policy every site states, so it cannot
drift silently:

* every ``.groupby(`` call passes ``observed=True`` explicitly -- the pandas
  2.x default (``observed=False``) fabricates empty categorical groups, which
  is the NEW-CAP-003 regression on the minimum stack;
* the ``dropna`` and ``sort`` arguments of each site are recorded below, so a
  change to how null keys or group order are treated is a reviewed edit here.
"""

from __future__ import annotations

import ast
from pathlib import Path

import aidatasetkit

PACKAGE_ROOT = Path(aidatasetkit.__file__).parent

#: (file, enclosing function) -> list of (dropna, sort) per groupby call, in
#: source order. "default" means the argument is not passed.
POLICY: dict[tuple[str, str], list[tuple[str, str]]] = {
    # W9 (D-110/D-111): split names per group (keys never null after the
    # notna filter; order irrelevant), and the class each repeated feature
    # value pins (null feature values are not evidence, so dropped).
    ("interop/records.py", "_groups_across_splits"): [("default", "False")],
    ("profiling/checks.py", "_is_weak_determinism"): [("True", "default")],
    # Key cardinality: null keys are a group of their own, order as found.
    ("contracts/discovery.py", "_score_pair"): [("False", "False"), ("False", "False")],
    ("contracts/relationship.py", "validate_relationship"): [
        ("False", "False"),
        ("False", "False"),
    ],
    ("transform/join.py", "_key_count_table"): [("False", "False"), ("False", "False")],
    # Grouped aggregation and pivot: null keys kept (and flagged, R1-C).
    ("transform/reshape.py", "group_aggregate"): [("False", "False")],
    ("transform/reshape.py", "pivot"): [("False", "False")],
    # Group-wise forward/backward fill: rows with a null group key are not in
    # any group (pandas default dropna=True), so they are not filled.
    ("transform/cleaning.py", "fill_missing"): [("default", "False")],
    # Deterministic-mapping (leakage) check and the grouped bar: complete
    # (feature, target) pairs only.
    ("profiling/checks.py", "_deterministic_mapping"): [("True", "default")],
    ("profiling/checks.py", "_pure_minority_level"): [("True", "default")],
    ("visualization/preparation.py", "_prepare_grouped_bar"): [("True", "default")],
    # Segment profiles are reported in key order, null segment included.
    ("segmentation/api.py", "profile_segments"): [("False", "True")],
    # Temporal per-group passes: null groups kept, input order kept.
    ("trends/compare.py", "_side_totals"): [("False", "False"), ("False", "False")],
    ("trends/rolling.py", "rolling_metrics"): [("False", "False")],
    ("trends/signals.py", "detect_trend"): [("False", "False")],
    ("trends/signals.py", "seasonality_indicators"): [("False", "False")],
    ("trends/signals.py", "temporal_anomaly_candidates"): [("False", "False")],
}


def _groupby_calls() -> dict[tuple[str, str], list[tuple[str, str, str]]]:
    found: dict[tuple[str, str], list[tuple[str, str, str]]] = {}
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        relative = path.relative_to(PACKAGE_ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

        def visit(node: ast.AST, function: str) -> None:
            for child in ast.iter_child_nodes(node):
                scope = function
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    scope = child.name
                if (
                    isinstance(child, ast.Call)
                    and isinstance(child.func, ast.Attribute)
                    and child.func.attr == "groupby"
                ):
                    keywords = {kw.arg: ast.unparse(kw.value) for kw in child.keywords}
                    found.setdefault((relative, scope), []).append(
                        (
                            keywords.get("observed", "default"),
                            keywords.get("dropna", "default"),
                            keywords.get("sort", "default"),
                        )
                    )
                visit(child, scope)

        visit(tree, "<module>")
    return found


def test_every_groupby_passes_observed_true() -> None:
    offenders = {
        site: calls
        for site, calls in _groupby_calls().items()
        if any(observed != "True" for observed, _dropna, _sort in calls)
    }
    assert not offenders, f"groupby without observed=True: {offenders}"


def test_the_null_key_and_order_policy_of_every_site_is_recorded() -> None:
    actual = {
        site: [(dropna, sort) for _observed, dropna, sort in calls]
        for site, calls in _groupby_calls().items()
    }
    assert actual == POLICY
