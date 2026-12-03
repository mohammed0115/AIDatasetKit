"""Deterministic customer/row segmentation primitives (G6).

Reuses G3 scaling, G4 statistics, and G5 ``compare_segments`` where required.
Does not duplicate join/aggregation/comparison engines.
"""

from aidatasetkit.segmentation.api import (
    CompositeMetricSpec,
    SegmentAssignment,
    SegmentProfile,
    WeightedMetricResult,
    assign_categorical_segments,
    assign_numeric_bins,
    assign_rule_segments,
    compare_assigned_segments,
    composite_metric,
    deterministic_score,
    percentile_ranks,
    profile_segments,
    scale_frame,
    weighted_metric,
)
from aidatasetkit.segmentation.scoring_inputs import ScoringInputs, prepare_scoring_inputs

__all__ = [
    "CompositeMetricSpec",
    "SegmentAssignment",
    "ScoringInputs",
    "SegmentProfile",
    "WeightedMetricResult",
    "assign_categorical_segments",
    "assign_numeric_bins",
    "assign_rule_segments",
    "compare_assigned_segments",
    "composite_metric",
    "deterministic_score",
    "percentile_ranks",
    "prepare_scoring_inputs",
    "profile_segments",
    "scale_frame",
    "weighted_metric",
]
