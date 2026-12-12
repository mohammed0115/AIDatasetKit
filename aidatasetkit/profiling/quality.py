"""Runs the quality checks and collects their findings.

:class:`DataQualityInspector` is deliberately thin. It builds the shared context,
calls each check in turn, and gathers the results. All the judgement lives in the
individual functions in :mod:`aidatasetkit.profiling.checks`, which is what keeps
this class from growing into a conditional the length of the file.

Nothing here modifies the data. The inspector reports; the analyst decides.
"""

from __future__ import annotations

import dataclasses
import difflib
import logging
from collections.abc import Hashable, Iterable, Mapping, Sequence

import pandas as pd

from aidatasetkit.core.config import KitConfig
from aidatasetkit.core.exceptions import ConfigurationError, SchemaError, ValidationError
from aidatasetkit.core.timeout import deadline_steps
from aidatasetkit.core.types import DatasetProfile, QualityIssue, QualityReport, TargetProfile
from aidatasetkit.profiling.checks import DEFAULT_CHECKS, Check
from aidatasetkit.profiling.context import DomainRule, QualityContext
from aidatasetkit.profiling.profiler import DataProfiler
from aidatasetkit.profiling.task_detector import TaskDetector

__all__ = ["DataQualityInspector", "DomainRule"]

_logger = logging.getLogger(__name__)


class DataQualityInspector:
    """Applies a collection of independent checks to a dataframe.

    Args:
        config: Every threshold the checks compare against.
        checks: The checks to run. Defaults to
            :data:`~aidatasetkit.profiling.checks.DEFAULT_CHECKS`. Supplying a
            different collection is how the set is narrowed or extended; no check
            reads a flag to decide whether it should run.
        profiler: Used when the caller does not already hold a profile.
        task_detector: Used when a target is named but no target profile is given.

    Example:
        >>> import pandas as pd
        >>> report = DataQualityInspector().inspect(pd.DataFrame({"a": [1, 1, 1]}))
        >>> report.by_code("constant_column")[0].column
        'a'
    """

    def __init__(
        self,
        config: KitConfig | None = None,
        *,
        checks: Sequence[Check] | None = None,
        profiler: DataProfiler | None = None,
        task_detector: TaskDetector | None = None,
    ) -> None:
        self._config = config if config is not None else KitConfig()
        self._checks: tuple[Check, ...] = tuple(
            DEFAULT_CHECKS if checks is None else checks
        )
        self._profiler = profiler if profiler is not None else DataProfiler(self._config)
        self._task_detector = (
            task_detector if task_detector is not None else TaskDetector(self._config)
        )

    @property
    def config(self) -> KitConfig:
        """The configuration the checks compare against."""
        return self._config

    @property
    def checks(self) -> tuple[Check, ...]:
        """The checks this inspector runs, in reporting order."""
        return self._checks

    def inspect(
        self,
        frame: pd.DataFrame,
        *,
        target: Hashable | None = None,
        id_column: Hashable | None = None,
        profile: DatasetProfile | None = None,
        target_profile: TargetProfile | None = None,
        domain_rules: Sequence[DomainRule] | None = None,
        feature_groups: Mapping[str, Sequence[Hashable]] | None = None,
        available_after_outcome: Sequence[Hashable] | None = None,
    ) -> QualityReport:
        """Run every check and collect the findings.

        Args:
            frame: The dataframe to inspect. It is read, never modified.
            target: Name of the target column, enabling the imbalance and leakage
                checks.
            id_column: Name of a column the caller already treats as an
                identifier, so it is not reported as a surprise.
            profile: A profile of the same frame, reused when available instead of
                measuring twice.
            target_profile: What is already known about the target. Detected from
                the frame when a target is named and this is omitted.
            domain_rules: Optional explicit domain constraints (G2-10). Source
                data is never repaired.
            feature_groups: Optional descriptor blocks, ``{name: columns}`` (for
                example ``RecordsFrame.feature_groups`` of a kit's records).
                Weak leakage signals of their columns are reported as one
                grouped advisory, ``descriptor_block_association``; strong
                signals stay per column (D-111).
            available_after_outcome: Columns known only after the outcome, as
                declared by the caller (D-141). Each one present in the frame
                is reported as an error, ``declared_post_outcome_column``; names
                not in the frame are ignored. No name heuristic adds to this
                list: when a value becomes available is something only the
                caller can know.

        Returns:
            A :class:`~aidatasetkit.core.types.QualityReport`.

        Raises:
            ValidationError: If ``frame`` is not a :class:`pandas.DataFrame`.
            SchemaError: If a named column is not present in the frame.
            ConfigurationError: If ``feature_groups`` puts a column in two
                groups or names the target.
        """
        if not isinstance(frame, pd.DataFrame):
            raise ValidationError(
                f"A pandas DataFrame is required, got {type(frame).__name__}."
            )
        for label, column in (("target", target), ("id_column", id_column)):
            if column is not None and column not in frame.columns:
                raise SchemaError(
                    f"The {label} {column!r} is not a column of this frame."
                )
        rules = tuple(domain_rules or ())
        for rule in rules:
            if rule.column not in frame.columns:
                raise SchemaError(
                    f"Domain rule column {rule.column!r} is not a column of this frame."
                )

        groups = _resolve_feature_groups(frame, feature_groups, target)
        resolved_profile = (
            profile if profile is not None else self._profiler.profile(frame)
        )
        context = QualityContext(
            profile=resolved_profile,
            config=self._config,
            target=target,
            target_profile=self._resolve_target_profile(frame, target, target_profile),
            id_column=id_column,
            domain_rules=rules,
            feature_groups=groups,
            available_after_outcome=declared_post_outcome_columns(
                frame, available_after_outcome, target
            ),
        )

        issues = []
        for check in deadline_steps(self._checks):
            issues.extend(check(frame, context))

        row_count = resolved_profile.row_count
        normalized = tuple(_ensure_affected_rows(issue, row_count) for issue in issues)
        return QualityReport(issues=normalized)

    def _resolve_target_profile(
        self,
        frame: pd.DataFrame,
        target: Hashable | None,
        target_profile: TargetProfile | None,
    ) -> TargetProfile | None:
        """Reuse a supplied target profile, or detect one when a target is named.

        A target whose task cannot be inferred is not an inspection failure. The
        checks that need it are skipped, the reason is logged, and every other
        check still runs.
        """
        if target_profile is not None or target is None:
            return target_profile
        try:
            return self._task_detector.detect(frame[target], target_name=target)
        except Exception as error:
            _logger.info(
                "Target %r could not be profiled (%s); target-dependent checks "
                "will be skipped.",
                target,
                error,
            )
            return None


def declared_post_outcome_columns(
    frame: pd.DataFrame,
    columns: Sequence[Hashable] | None,
    target: Hashable | None,
    *,
    roles: Sequence[Hashable | None] = (),
    error: type[Exception] = ConfigurationError,
) -> tuple[Hashable, ...]:
    """Validate the ``available_after_outcome`` declaration against ``frame`` (D-141).

    A name that is not a column is refused, never ignored: a misspelt
    declaration would otherwise leave the real column in the inputs (Gate 8,
    W12). Used by the inspector and by every entry point that fits a model.

    Raises:
        error: For a non-list, the target or a role column, or an unknown name.
    """
    if columns is None:
        return ()
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise error(
            "available_after_outcome must be a sequence of column names, such as "
            "['refund_date']."
        )
    if target is not None and target in columns:
        raise error(
            f"available_after_outcome names the target {target!r}; list the columns "
            "recorded after the outcome, not the outcome itself."
        )
    if any(r is not None and r in columns for r in roles):
        raise error(
            "available_after_outcome names the group_column or time_column; list "
            "only input columns recorded after the outcome."
        )
    declared = tuple(dict.fromkeys(columns))
    unknown = [c for c in declared if c not in frame.columns]
    if unknown:
        raise error(_unknown_columns_message(unknown, frame.columns))
    return declared


def _unknown_columns_message(unknown: Sequence[Hashable], columns: Iterable[Hashable]) -> str:
    names = [str(c) for c in columns]
    hints = []
    for name in unknown:
        close = difflib.get_close_matches(str(name), names, n=1)
        hints.append(f"{name!r} (did you mean {close[0]!r}?)" if close else repr(name))
    return (
        "available_after_outcome names column(s) the frame does not have: "
        f"{', '.join(hints)}. A misspelt name would leave the real column in the "
        "inputs, so it is refused."
    )


def _resolve_feature_groups(
    frame: pd.DataFrame,
    feature_groups: Mapping[str, Sequence[Hashable]] | None,
    target: Hashable | None,
) -> tuple[tuple[str, tuple[Hashable, ...]], ...]:
    """Validate declared descriptor blocks against the frame (D-111)."""
    if feature_groups is None:
        return ()
    if not isinstance(feature_groups, Mapping):
        raise ConfigurationError("feature_groups must map a group name to its columns.")
    seen: dict[Hashable, str] = {}
    resolved: list[tuple[str, tuple[Hashable, ...]]] = []
    for name, columns in feature_groups.items():
        if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
            raise ConfigurationError(
                f"feature_groups[{name!r}] must be a sequence of column names."
            )
        for column in columns:
            if column not in frame.columns:
                raise SchemaError(
                    f"feature_groups[{name!r}] names {column!r}, which is not a column "
                    "of this frame."
                )
            if target is not None and column == target:
                raise ConfigurationError(
                    f"feature_groups[{name!r}] names the target {column!r}."
                )
            if column in seen:
                raise ConfigurationError(
                    f"Column {column!r} is in feature groups {seen[column]!r} and {name!r}."
                )
            seen[column] = str(name)
        resolved.append((str(name), tuple(columns)))
    return tuple(resolved)


def _ensure_affected_rows(issue: QualityIssue, row_count: int) -> QualityIssue:
    """Attach uniform affected_row_count / affected_row_ratio (G2-19)."""
    count = issue.affected_row_count
    details = dict(issue.details)
    if count is None:
        for key in (
            "affected_row_count",
            "missing_count",
            "duplicate_row_count",
            "outlier_count",
            "infinite_count",
            "empty_string_count",
            "zero_count",
            "negative_count",
            "invalid_count",
            "count",
        ):
            if key in details and details[key] is not None:
                count = int(details[key])
                break
    if count is None:
        count = 0
    ratio = issue.affected_row_ratio
    if ratio is None and "affected_row_ratio" in details and details["affected_row_ratio"] is not None:
        ratio = float(details["affected_row_ratio"])
    if ratio is None:
        ratio = (float(count) / float(row_count)) if row_count else 0.0
    details.setdefault("affected_row_count", int(count))
    details.setdefault("affected_row_ratio", float(ratio))
    return dataclasses.replace(
        issue,
        details=details,
        affected_row_count=int(count),
        affected_row_ratio=float(ratio),
    )
