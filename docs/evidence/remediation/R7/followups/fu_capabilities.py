"""R7 follow-up for capabilities probes whose output changed without a clear verdict.
1. gap_unicode_context_export 'RLM preserved: False': is it the AI-002 default-deny digest of
   group labels (intended) or a loss of the character? Oracle: the str with U+200F.
2. gap_concurrency readers 'none' counts: is NoPublishedRunError ever raised *after* a run was
   published (a pointer-swap gap) or only before the first publish? Oracle: wall-clock ordering."""
import json, multiprocessing as mp, pathlib, tempfile, time
import pandas as pd

def rlm():
    from aidatasetkit.trends import aggregate_by_period
    from aidatasetkit.evidence import build_analytical_context, canonical_json
    from aidatasetkit.evidence.agent_context import result_payload
    df = pd.DataFrame({"t": pd.date_range("2024-01-01", periods=4, freq="W"),
                       "city": ["الخرطوم", "بحري‏", "بحري", "جدة"], "amt": [1.0, 2, 3, 4]})
    tr = aggregate_by_period(df, time_column="t", frequency="month",
                             aggregations=[{"column": "amt", "fn": "sum", "name": "s"}], group_by=["city"])
    for pol in ("digest", "clear"):
        p = result_payload(tr, label_policy=pol)
        cities = [r["city"] for r in p["results"]]
        ctx = build_analytical_context(temporal=p, redact_values=False)
        cj = canonical_json(ctx.to_dict()); cj = cj if isinstance(cj, str) else cj.decode()
        print(f"label_policy={pol}: labels={cities} distinct={len(set(cities))} (oracle 4) "
              f"| RLM in context: {chr(0x200f) in cj or '\\u200f' in cj.lower()}")

def _writer(out, k, q):
    from aidatasetkit.evidence import publish_run
    for j in range(5):
        publish_run(pathlib.Path(out), {"audit.json": json.dumps({"w": k, "n": j}), "report.html": "<p>x</p>" * 200})
        q.put(("published", time.time()))

def _reader(out, seconds, q):
    from aidatasetkit.evidence import read_current
    stop = time.time() + seconds; ok = bad = 0; nones = []
    while time.time() < stop:
        t0 = time.time()  # the call *starts* here; a none is a gap only if t0 > a finished publish
        try:
            read_current(pathlib.Path(out)); ok += 1
        except Exception as e:
            if type(e).__name__ == "NoPublishedRunError": nones.append(t0)
            else: bad += 1
    q.put(("reader", (ok, bad, nones)))

def conc():
    out = tempfile.mkdtemp(prefix="r7-conc-"); ctx = mp.get_context("spawn"); q = ctx.Manager().Queue()
    ps = [ctx.Process(target=_reader, args=(out, 8, q)) for _ in range(2)]
    ps += [ctx.Process(target=_writer, args=(out, k, q)) for k in range(6)]
    for p in ps: p.start()
    for p in ps: p.join(120)
    pubs, readers = [], []
    while not q.empty():
        kind, v = q.get()
        (pubs if kind == "published" else readers).append(v)
    first = min(pubs)
    for ok, bad, nones in readers:
        after = sum(t > first for t in nones)
        print(f"reader ok={ok} bad={bad} none={len(nones)} none_started_after_first_publish={after} (oracle 0)")
    print("published runs:", len(pubs), "(oracle 30)")

if __name__ == "__main__":
    rlm(); conc()
