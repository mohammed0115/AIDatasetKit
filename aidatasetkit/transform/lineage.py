"""Transform pipeline lineage (G3-17 completion beyond preprocessing lineage).

G3-17 original certification covers FittedPreprocessor.lineage() / FeatureLineage
in the audit artifact. That certification remains valid.

This module records ordered general-purpose transform steps (including multi-input
joins) without replacing or demoting the preprocessing lineage architecture.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

def _empty_metrics() -> Mapping[str, int]:
    return MappingProxyType({})


import pandas as pd

from aidatasetkit.core.exceptions import ValidationError
from aidatasetkit.transform.executor import apply_transform
from aidatasetkit.transform.join import JoinResult, apply_join
from aidatasetkit.transform.types import (
    JOIN_TABLES,
    TransformLimits,
    TransformOperation,
    TransformResult,
    operation_evidence,
)

__all__ = ["TransformStepRecord", "TransformPipeline", "TransformPipelineResult"]


@dataclass(frozen=True, slots=True)
class TransformStepRecord:
    """One privacy-safe transform step in order."""

    index: int
    operation_id: str
    parameters: Mapping[str, Any]
    input_fingerprints: Mapping[str, str]
    output_fingerprint: str
    input_schema_fingerprints: Mapping[str, str]
    output_schema_fingerprint: str
    input_row_counts: Mapping[str, int]
    output_row_count: int
    output_column_count: int
    status: str
    metrics: Mapping[str, int] = field(default_factory=_empty_metrics)
    warnings: tuple[str, ...] = ()
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "operation_id": self.operation_id,
            "parameters": dict(self.parameters),
            "input_fingerprints": dict(self.input_fingerprints),
            "output_fingerprint": self.output_fingerprint,
            "input_schema_fingerprints": dict(self.input_schema_fingerprints),
            "output_schema_fingerprint": self.output_schema_fingerprint,
            "input_row_counts": {k: int(v) for k, v in self.input_row_counts.items()},
            "output_row_count": self.output_row_count,
            "output_column_count": self.output_column_count,
            "status": self.status,
            "metrics": {k: int(v) for k, v in self.metrics.items()},
            "warnings": list(self.warnings),
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class TransformPipelineResult:
    frame: pd.DataFrame
    steps: tuple[TransformStepRecord, ...]
    final_fingerprint: str
    final_schema_fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": [step.to_dict() for step in self.steps],
            "step_count": len(self.steps),
            "final_fingerprint": self.final_fingerprint,
            "final_schema_fingerprint": self.final_schema_fingerprint,
            "output_row_count": int(len(self.frame)),
            "output_column_count": int(self.frame.shape[1]),
        }


@dataclass
class TransformPipeline:
    """Ordered transform execution with lineage records."""

    limits: TransformLimits | None = None
    _steps: list[TransformStepRecord] = field(default_factory=list, init=False, repr=False)

    def run(
        self,
        frame: pd.DataFrame,
        operations: Sequence[TransformOperation],
        *,
        frames: Mapping[str, pd.DataFrame] | None = None,
    ) -> TransformPipelineResult:
        """Apply operations in order.

        Single-input ops use the current working frame. ``join_tables`` requires
        ``frames`` to contain ``\"right\"`` (and uses the working frame as left).
        """
        if not isinstance(frame, pd.DataFrame):
            raise ValidationError("TransformPipeline.run requires a DataFrame.")
        working = frame
        extras = dict(frames or {})
        records: list[TransformStepRecord] = []
        for index, operation in enumerate(operations):
            if not isinstance(operation, TransformOperation):
                raise ValidationError(
                    f"operations[{index}] must be a TransformOperation."
                )
            try:
                if operation.operation_id == JOIN_TABLES:
                    right = extras.get("right")
                    if right is None:
                        raise ValidationError(
                            "join_tables requires frames['right'] in TransformPipeline.run."
                        )
                    joined = apply_join(
                        working, right, operation, limits=self.limits
                    )
                    record = _from_join(index, joined)
                    working = joined.frame
                else:
                    transformed = apply_transform(working, operation, limits=self.limits)
                    record = _from_transform(index, transformed)
                    working = transformed.frame
                records.append(record)
            except Exception as exc:  # noqa: BLE001 — record failure then re-raise
                evidence = operation_evidence(operation)
                records.append(
                    TransformStepRecord(
                        index=index,
                        operation_id=operation.operation_id,
                        parameters=MappingProxyType(evidence.get("parameters", {})),
                        input_fingerprints=MappingProxyType({}),
                        output_fingerprint="",
                        input_schema_fingerprints=MappingProxyType({}),
                        output_schema_fingerprint="",
                        input_row_counts=MappingProxyType({}),
                        output_row_count=0,
                        output_column_count=0,
                        status="error",
                        error=type(exc).__name__,
                    )
                )
                self._steps = records
                raise
        self._steps = records
        from aidatasetkit.core.fingerprint import (
            dataset_fingerprint,
            schema_fingerprint,
        )

        return TransformPipelineResult(
            frame=working,
            steps=tuple(records),
            final_fingerprint=dataset_fingerprint(working),
            final_schema_fingerprint=schema_fingerprint(working),
        )

    @property
    def steps(self) -> tuple[TransformStepRecord, ...]:
        return tuple(self._steps)


def _from_transform(index: int, result: TransformResult) -> TransformStepRecord:
    evidence = operation_evidence(result.operation)
    return TransformStepRecord(
        index=index,
        operation_id=result.operation.operation_id,
        parameters=MappingProxyType(evidence.get("parameters", {})),
        input_fingerprints=MappingProxyType({"primary": result.input_fingerprint}),
        output_fingerprint=result.output_fingerprint,
        input_schema_fingerprints=MappingProxyType(
            {"primary": result.input_schema_fingerprint}
        ),
        output_schema_fingerprint=result.output_schema_fingerprint,
        input_row_counts=MappingProxyType({"primary": result.input_row_count}),
        output_row_count=result.output_row_count,
        output_column_count=result.output_column_count,
        status="ok",
        metrics=result.metrics,
        warnings=result.warnings,
    )


def _from_join(index: int, result: JoinResult) -> TransformStepRecord:
    evidence = operation_evidence(result.operation)
    return TransformStepRecord(
        index=index,
        operation_id=result.operation.operation_id,
        parameters=MappingProxyType(evidence.get("parameters", {})),
        input_fingerprints=MappingProxyType(
            {"left": result.left_fingerprint, "right": result.right_fingerprint}
        ),
        output_fingerprint=result.output_fingerprint,
        input_schema_fingerprints=MappingProxyType(
            {
                "left": result.left_schema_fingerprint,
                "right": result.right_schema_fingerprint,
            }
        ),
        output_schema_fingerprint=result.output_schema_fingerprint,
        input_row_counts=MappingProxyType(
            {"left": result.left_row_count, "right": result.right_row_count}
        ),
        output_row_count=result.output_row_count,
        output_column_count=result.output_column_count,
        status="ok",
        metrics=MappingProxyType(
            {
                **dict(result.metrics),
                "matched_row_count": result.matched_row_count,
                "left_unmatched_row_count": result.left_unmatched_row_count,
                "right_unmatched_row_count": result.right_unmatched_row_count,
            }
        ),
        warnings=result.warnings,
    )
