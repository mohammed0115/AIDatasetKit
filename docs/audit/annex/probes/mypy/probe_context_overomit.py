"""Shows the str-limitations bug causes an extra (unnecessary) section omission."""
from aidatasetkit.evidence import build_analytical_context, context_builder as cb
from aidatasetkit.evidence.context_types import ContextLimits, ContextSection
blob = {"metric_values": [round(i * 1.5, 3) for i in range(60)]}
one = build_analytical_context(statistics=blob, limits=ContextLimits(max_serialized_bytes=10**7))
budget = one.serialized_size_bytes() + 280
def run(label):
    ctx = build_analytical_context(statistics=blob, temporal=blob, limits=ContextLimits(max_serialized_bytes=budget))
    om = [k for k, s in ctx.sections.items() if s.status.value == "omitted"]
    print(label, "budget", budget, "omitted:", om, "size", ctx.serialized_size_bytes())
run("AS SHIPPED:")
_orig = cb.ContextSection
def fixed(**kw):
    if isinstance(kw.get("limitations"), str):
        kw["limitations"] = (kw["limitations"],)
    return _orig(**kw)
cb.ContextSection = fixed
run("WITH 1-TUPLE FIX:")
