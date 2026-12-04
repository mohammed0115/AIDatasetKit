"""NEW-R4B-002 probe: lineage outputs for features labelled 0 and "0".

The planner refuses such labels, so the probe hands AuditBuilder's lineage step
a minimal plan (decisions 0 and "0") and a lineage mapping, as a caller of
AuditBuilder.build may. Run from outside the repository with PYTHONPATH set.
"""
from aidatasetkit.evidence import AuditBuilder
from aidatasetkit.preprocessing import FeatureAction, FeatureDecision, FeatureRole


class Plan:
    decisions = tuple(
        FeatureDecision(feature=f, role=FeatureRole.NUMERIC, action=FeatureAction.INCLUDE,
                        reason_code="numeric", reason="numeric", steps=("impute_median",))
        for f in (0, "0")
    )

    def spec_for(self, feature):
        return object()


try:
    for entry in AuditBuilder()._lineage_evidence(Plan(), {0: ("from_int",), "0": ("from_str",)}):
        print(entry.source.token, "->", entry.outputs)
except Exception as error:  # noqa: BLE001
    print(type(error).__name__ + ":", error)
