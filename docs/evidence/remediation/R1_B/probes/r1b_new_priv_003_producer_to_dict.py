"""R1-B NEW-PRIV-003: group/segment labels reach the AI context through a producer's own to_dict().

No result_payload involved. Synthetic names that match no e-mail/phone pattern. Prints counts only."""
import pandas as pd
from aidatasetkit.evidence import build_analytical_context
from aidatasetkit.trends import financial_trend, compare_segments
names = [f"Canary Clientname-{i:04d}" for i in range(3)]
frame = pd.DataFrame({"client": [names[i % 3] for i in range(9)],
    "date": pd.to_datetime(["2024-01-05"] * 3 + ["2024-02-05"] * 3 + ["2024-03-05"] * 3),
    "amount": [0.0, 1.0, 2.0] * 3, "cost": [1.0] * 9})
fin = financial_trend(frame, time_column="date", frequency="month", revenue_column="amount", cost_column="cost", group_by=["client"])
js = build_analytical_context(temporal=fin).to_json()
print("financial_trend passed directly (to_dict only): client labels leaked", sum(n in js for n in names), "of 3")
seg = compare_segments(frame, segment_column="client", segment_a=names[0], segment_b=names[1], value_columns=["amount"])
js = build_analytical_context(comparisons=seg).to_json()
print("compare_segments passed directly (to_dict only): segment labels leaked", sum(n in js for n in names[:2]), "of 2")
