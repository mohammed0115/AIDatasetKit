from aidatasetkit.evidence import build_analytical_context
from aidatasetkit.evidence.context_types import ContextLimits
blob = {"metric_values": [round(i * 1.5, 3) for i in range(60)]}
base = build_analytical_context(limits=ContextLimits(max_serialized_bytes=10**7))
print("empty context bytes:", base.serialized_size_bytes())
one = build_analytical_context(statistics=blob, limits=ContextLimits(max_serialized_bytes=10**7))
print("with one blob bytes:", one.serialized_size_bytes())
budget = one.serialized_size_bytes() + 280   # each payload fits alone, both together do not
ctx = build_analytical_context(statistics=blob, temporal=blob,
                               limits=ContextLimits(max_serialized_bytes=budget))
d = ctx.to_dict()
for key, sec in d["sections"].items():
    if sec["status"] == "omitted":
        print(key, "omitted; to_dict limitations type:", type(sec["limitations"]).__name__,
              "len=", len(sec["limitations"]), "first6=", sec["limitations"][:6])
        print("  attribute:", type(ctx.sections[key].limitations).__name__, repr(ctx.sections[key].limitations)[:90])
import json
sec = d["sections"]["temporal"]
print("serialized omitted-section limitations bytes:", len(json.dumps(sec["limitations"], separators=(",",":"))),
      "vs as one string:", len(json.dumps(["".join(sec["limitations"])], separators=(",",":"))))
