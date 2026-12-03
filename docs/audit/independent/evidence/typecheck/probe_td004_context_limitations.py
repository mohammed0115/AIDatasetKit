"""TD-MYPY-004 via the public build_analytical_context(); sweeps budgets to force the late-omission loop."""
import json
from aidatasetkit.evidence import build_analytical_context
from aidatasetkit.evidence.context_types import ContextLimits
import aidatasetkit.evidence.context_builder as cb

stats = {"columns": {f"c{i}": {"mean": i * 1.5, "std": 2.0, "n": 100} for i in range(12)}}
temporal = {"series": [{"name": f"s{i}", "slope": 0.1 * i, "n": 50} for i in range(12)]}
full = build_analytical_context(statistics=stats, temporal=temporal, limits=ContextLimits(max_serialized_bytes=10**6))
size = lambda c: len(json.dumps(c.to_dict(), sort_keys=True))
print("full size", size(full))

def run(budget, patched=False):
    orig = cb.ContextSection
    if patched:  # what the 1-tuple fix would do; probe-only monkeypatch
        def ctor(**kw):
            if isinstance(kw.get("limitations"), str): kw["limitations"] = (kw["limitations"],)
            return orig(**kw)
        cb.ContextSection = ctor
    try:
        return build_analytical_context(statistics=stats, temporal=temporal, limits=ContextLimits(max_serialized_bytes=budget))
    except Exception as e:
        return e
    finally:
        cb.ContextSection = orig

shown = False
for budget in range(1024, size(full), 32):
    c = run(budget)
    if isinstance(c, Exception): continue
    om = [k for k, s in c.sections.items() if s.status.value == "omitted" and s.limitations]
    if not om: continue
    d = c.to_dict()["sections"][om[0]]["limitations"]
    fixed = run(budget, patched=True)
    if isinstance(fixed, Exception): print(budget, 'fixed variant refuses:', type(fixed).__name__); continue
    print(f"budget={budget} omitted_as_shipped={[k for k,s in c.sections.items() if s.status.value=='omitted']} "
          f"omitted_with_1tuple={[k for k,s in fixed.sections.items() if s.status.value=='omitted']}")
    if not shown:
        print("limitations attr type:", type(c.sections[om[0]].limitations).__name__)
        print("serialized limitations: n_elems=%d first5=%r" % (len(d), d[:5]))
        shown = True
