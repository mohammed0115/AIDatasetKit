"""RV4-002: published class counts drop a label that shares another's text.

Expected: counts for 0 and "0" both survive (4 and 7).
Observed: one key, "0", holding 7. The count 4 is gone.
"""
import aidatasetkit

print("FILE", aidatasetkit.__file__)
from aidatasetkit.core.types import TargetProfile, TaskType
from aidatasetkit.evidence.builder import AuditBuilder

profile = TargetProfile(
    task_type=TaskType.CLASSIFICATION,
    target_name="y",
    n_classes=2,
    classes=(0, "0"),
    class_counts={0: 4, "0": 7},
    class_ratios={0: 4 / 11, "0": 7 / 11},
)
print("EXPECTED_COUNTS", {0: 4, "0": 7})
print("OBSERVED_TO_DICT", profile.to_dict()["class_counts"])
print("OBSERVED_RATIOS", profile.to_dict()["class_ratios"])
evidence = AuditBuilder._target_evidence(profile)
print("OBSERVED_EVIDENCE_COUNTS", evidence.class_counts)
print("OBSERVED_EVIDENCE_LABELS", evidence.class_labels)
