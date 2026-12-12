"""The shared input every quality check receives.

The context exists so that twelve checks do not each recompute unique counts,
missing ratios, and quartiles over the same frame. Everything measurable once is
measured once, by the profiler, and handed to the checks.

It stays a value object on purpose: it carries the profile, the configuration,
and what is known about the target, and it has no behaviour of its own beyond
small lookups. Checks that need something else compute it themselves from the
frame rather than growing this object into a god context.
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass
from typing import Any

from aidatasetkit.core.config import KitConfig
from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.core.types import ColumnProfile, DatasetProfile, TargetProfile

__all__ = ["DomainRule", "QualityContext"]


@dataclass(frozen=True, slots=True)
class DomainRule:
    """An explicit domain constraint for one column (G2-10).

    Exactly one of ``allowed_values``, ``minimum``, or ``maximum`` may be used
    alone or together for numeric ranges. Rules never mutate source data.
    """

    column: Hashable
    allowed_values: tuple[Any, ...] | None = None
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if (
            self.allowed_values is None
            and self.minimum is None
            and self.maximum is None
        ):
            raise ValidationError(
                "DomainRule requires allowed_values and/or minimum/maximum."
            )


@dataclass(frozen=True, slots=True)
class QualityContext:
    """What a quality check may rely on besides the frame itself.

    Attributes:
        profile: Measurements already taken over the frame.
        config: Every threshold the checks compare against. No check defines its
            own constant.
        target: Name of the target column, when one is known.
        target_profile: What the task detector concluded about the target, when a
            target was supplied.
        id_column: Name of an identifier column the caller has already declared,
            so that checks do not report it as a surprise.
        domain_rules: Optional explicit domain constraints evaluated by
            :func:`~aidatasetkit.profiling.checks.check_domain_rules`.
        feature_groups: Declared descriptor blocks as ``(name, columns)``
            pairs (for example the feature families of an image kit's records).
            The leakage check reports the weak signals of their columns as one
            grouped advisory (D-111); strong signals stay per column.
        available_after_outcome: Columns the caller declared to be known only
            after the outcome (D-141). Each present one is an error-level
            ``declared_post_outcome_column``. Statistics cannot see when a
            value becomes available; only the caller can say so.
    """

    profile: DatasetProfile
    config: KitConfig
    target: Hashable | None = None
    target_profile: TargetProfile | None = None
    id_column: Hashable | None = None
    domain_rules: tuple[DomainRule, ...] = ()
    feature_groups: tuple[tuple[str, tuple[Hashable, ...]], ...] = ()
    available_after_outcome: tuple[Hashable, ...] = ()

    @property
    def feature_profiles(self) -> tuple[ColumnProfile, ...]:
        """Column profiles excluding the target and the declared identifier."""
        excluded = {name for name in (self.target, self.id_column) if name is not None}
        return tuple(
            profile
            for profile in self.profile.column_profiles
            if profile.name not in excluded
        )

    def feature_group_of(self) -> dict[Hashable, str]:
        """Declared descriptor block of each grouped column."""
        return {column: name for name, columns in self.feature_groups for column in columns}

    def is_reserved(self, column: Hashable) -> bool:
        """Whether ``column`` is the target or the declared identifier."""
        return column in {
            name for name in (self.target, self.id_column) if name is not None
        }
