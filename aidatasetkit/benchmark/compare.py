"""Compare two benchmark reports measured on comparable environments.

A change is called an improvement or a regression only when the two sets of
warm timings do not overlap *and* the medians differ by more than
``threshold`` (default 10%). Anything else is ``no_significant_change``: the
difference is within what repeated measurement already shows. Output digests
are compared too, so a faster result that changed its answer is visible.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CaseComparison",
    "compare_reports",
    "comparable_environments",
    "report_to_markdown",
    "to_markdown",
]

_ENVIRONMENT_KEYS = (
    "python_version",
    "os_name",
    "machine",
    "cpu_model",
    "cpu_count",
    "dependency_versions",
)


@dataclass(frozen=True)
class CaseComparison:
    name: str
    rows: int | None
    before_status: str
    after_status: str
    before_median: float | None
    after_median: float | None
    ratio: float | None
    verdict: str
    before_rss_incremental: int | None
    after_rss_incremental: int | None
    before_tracemalloc: int | None
    after_tracemalloc: int | None
    same_output: bool | None

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def comparable_environments(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[str]:
    """Names of environment fields that differ (an empty list means comparable)."""
    left = before.get("environment", {})
    right = after.get("environment", {})
    return [key for key in _ENVIRONMENT_KEYS if left.get(key) != right.get(key)]


def _verdict(before: Mapping[str, Any], after: Mapping[str, Any], threshold: float) -> str:
    if before.get("status") != "success" or after.get("status") != "success":
        return f"{before.get('status')}->{after.get('status')}"
    b = before.get("warm_seconds") or []
    a = after.get("warm_seconds") or []
    if not a or not b:
        # A single call has no spread to compare against; report the ratio of
        # the cold calls under a label that makes no improvement claim.
        if before.get("cold_seconds") and after.get("cold_seconds"):
            return "single_call_only"
        return "not_measured"
    ratio = after["median_seconds"] / before["median_seconds"]
    if max(a) < min(b) and ratio < 1 - threshold:
        return "improved"
    if min(a) > max(b) and ratio > 1 + threshold:
        return "regressed"
    return "no_significant_change"


def compare_reports(
    before: Mapping[str, Any], after: Mapping[str, Any], *, threshold: float = 0.10
) -> list[CaseComparison]:
    """Pair cases by (name, rows) and compare them."""
    old = {(c["name"], c.get("rows")): c for c in before.get("cases", [])}
    out: list[CaseComparison] = []
    for case in after.get("cases", []):
        key = (case["name"], case.get("rows"))
        prior = old.get(key)
        if prior is None:
            continue
        ratio = None
        if prior.get("median_seconds") and case.get("median_seconds"):
            ratio = case["median_seconds"] / prior["median_seconds"]
        elif prior.get("cold_seconds") and case.get("cold_seconds"):
            ratio = case["cold_seconds"] / prior["cold_seconds"]
        same = None
        if prior.get("digest") and case.get("digest"):
            same = prior["digest"] == case["digest"]
        out.append(
            CaseComparison(
                name=case["name"],
                rows=case.get("rows"),
                before_status=prior.get("status", "?"),
                after_status=case.get("status", "?"),
                before_median=prior.get("median_seconds") or prior.get("cold_seconds"),
                after_median=case.get("median_seconds") or case.get("cold_seconds"),
                ratio=ratio,
                verdict=_verdict(prior, case, threshold),
                before_rss_incremental=prior.get("rss_incremental_peak_bytes"),
                after_rss_incremental=case.get("rss_incremental_peak_bytes"),
                before_tracemalloc=prior.get("tracemalloc_peak_bytes"),
                after_tracemalloc=case.get("tracemalloc_peak_bytes"),
                same_output=same,
            )
        )
    return out


def _seconds(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value * 1000:.1f} ms" if value < 1 else f"{value:.2f} s"


def _mib(value: int | None) -> str:
    return "—" if value is None else f"{value / 2**20:.1f}"


def to_markdown(rows: Sequence[CaseComparison]) -> str:
    lines = [
        "| Case | Rows | Before median | After median | After/before | Verdict "
        "| ΔRSS MiB before→after | tracemalloc MiB before→after | Same output |",
        "|---|---:|---:|---:|---:|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row.name} | {row.rows:,} | {_seconds(row.before_median)} "
            f"| {_seconds(row.after_median)} "
            f"| {'—' if row.ratio is None else f'{row.ratio:.2f}'} | {row.verdict} "
            f"| {_mib(row.before_rss_incremental)} → {_mib(row.after_rss_incremental)} "
            f"| {_mib(row.before_tracemalloc)} → {_mib(row.after_tracemalloc)} "
            f"| {'—' if row.same_output is None else ('yes' if row.same_output else 'NO')} |"
        )
    return "\n".join(lines)


def report_to_markdown(report: Mapping[str, Any]) -> str:
    """One row per (case, size) of a single report, every measured field shown."""
    lines = [
        "| Case | Rows | Status | Cold | Warm median (min–max, n) | Peak RSS MiB "
        "| ΔRSS MiB | tracemalloc MiB | Deterministic | RAM free at start GiB |",
        "|---|---:|---|---:|---|---:|---:|---:|---|---:|",
    ]
    for case in report.get("cases", []):
        warm = case.get("warm_seconds") or []
        spread = (
            f"{_seconds(case.get('median_seconds'))} "
            f"({_seconds(case.get('min_seconds'))}–{_seconds(case.get('max_seconds'))}, {len(warm)})"
            if warm
            else "single call" if case.get("cold_seconds") else "—"
        )
        free = case.get("ram_available_at_start_bytes")
        status = case.get("status", "?")
        if status != "success" and case.get("limit_name"):
            status = f"{status} ({case['limit_name']})"
        deterministic = case.get("deterministic")
        lines.append(
            f"| {case['name']} | {case.get('rows') or 0:,} | {status} "
            f"| {_seconds(case.get('cold_seconds'))} | {spread} "
            f"| {_mib(case.get('rss_peak_bytes'))} | {_mib(case.get('rss_incremental_peak_bytes'))} "
            f"| {_mib(case.get('tracemalloc_peak_bytes'))} "
            f"| {'—' if deterministic is None else ('yes' if deterministic else 'NO')} "
            f"| {'—' if free is None else f'{free / 2**30:.1f}'} |"
        )
    return "\n".join(lines)
