"""§14 concurrency (bounded):
 A. 8 threads profile/inspect the same frame at once -> every result equals the single-threaded result.
 B. 6 processes x 5 publish_run() into one output directory while 2 readers poll read_current():
    every reader sees a complete verified run; at the end every run dir verifies against its manifest
    (sha256 recomputed here with hashlib) and CURRENT names one of the published runs.
 C. 4 threads run trends/statistics on shared inputs -> deterministic.
Oracles: single-threaded reference results; hashlib over the published bytes."""
import concurrent.futures as cf, hashlib, json, multiprocessing as mp, pathlib, tempfile, time
import numpy as np, pandas as pd

def frame():
    rng = np.random.default_rng(11)
    n = 3000
    return pd.DataFrame({"a": rng.normal(size=n), "b": rng.choice(["x", "y", "z", ""], n),
                         "c": np.where(rng.random(n) < .1, np.nan, rng.random(n)), "y": rng.integers(0, 2, n)})

def part_a():
    from aidatasetkit.profiling import DataProfiler, DataQualityInspector
    f = frame()
    ref_p = json.dumps(DataProfiler().profile(f).to_dict(), sort_keys=True, default=str)
    ref_q = [(i.code, str(i.column)) for i in DataQualityInspector().inspect(f, target="y").issues]
    def work(_):
        p = json.dumps(DataProfiler().profile(f).to_dict(), sort_keys=True, default=str)
        q = [(i.code, str(i.column)) for i in DataQualityInspector().inspect(f, target="y").issues]
        return p == ref_p and q == ref_q
    with cf.ThreadPoolExecutor(8) as ex:
        res = list(ex.map(work, range(32)))
    print(f"A threads profile/inspect: {sum(res)}/{len(res)} identical to single-threaded reference")

def _writer(out, k):
    from aidatasetkit.evidence import publish_run
    ids = []
    for j in range(5):
        r = publish_run(pathlib.Path(out), {"audit.json": json.dumps({"writer": k, "n": j}), "report.html": f"<p>{k}-{j}</p>" * 200})
        ids.append(r.run_id)
    return ids

def _reader(out, seconds):
    from aidatasetkit.evidence import read_current
    ok = bad = none = 0
    stop_at = time.time() + seconds
    while time.time() < stop_at:
        try:
            read_current(pathlib.Path(out)); ok += 1
        except Exception as e:
            if type(e).__name__ == "NoPublishedRunError":
                none += 1
            else:
                bad += 1; print("reader error:", type(e).__name__, str(e)[:120])
    return ok, bad, none

def part_b():
    out = tempfile.mkdtemp(prefix="cap-conc-")
    ctx = mp.get_context("spawn")
    with ctx.Pool(8) as pool:
        stop = 8
        readers = [pool.apply_async(_reader, (out, stop)) for _ in range(2)]
        writers = [pool.apply_async(_writer, (out, k)) for k in range(6)]
        ids = [i for w in writers for i in w.get(timeout=120)]
        rs = [r.get(timeout=120) for r in readers]
    runs = pathlib.Path(out) / "runs"
    verified = 0
    for d in runs.iterdir():
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        files = m.get("files", {})
        good = len(files) == 2
        for name, meta in (files.items() if isinstance(files, dict) else [(f["name"], f) for f in files]):
            want = meta["sha256"] if isinstance(meta, dict) else meta
            if hashlib.sha256((d / name).read_bytes()).hexdigest() != want:
                good = False
        verified += good
    cur = (pathlib.Path(out) / "CURRENT").read_text(encoding="utf-8")
    cur_id = json.loads(cur).get("run_id") if cur.strip().startswith("{") else cur.strip()
    staging = list((pathlib.Path(out) / ".staging").glob("*")) if (pathlib.Path(out) / ".staging").exists() else []
    print(f"B publish: {len(ids)} runs published, {len(set(ids))} distinct ids, {verified}/{len(list(runs.iterdir()))} run dirs verify by hashlib; "
          f"CURRENT names a published run: {cur_id in ids}; readers ok/bad/none={[r for r in rs]}; staging debris={len(staging)}")

def part_c():
    from aidatasetkit.trends import detect_trend, aggregate_by_period
    from aidatasetkit.statistics import correlation
    t = pd.DataFrame({"t": pd.date_range("2024-01-01", periods=400, freq="D"), "v": np.sin(np.arange(400) / 9) + np.arange(400) / 50})
    ref = (detect_trend(t, value_column="v", order_by="t").to_dict(), aggregate_by_period(t, time_column="t", frequency="month", aggregations=[{"column": "v", "fn": "sum", "name": "s"}]).frame.to_dict("list"), correlation(t["v"], np.arange(400.0)).to_dict() if hasattr(correlation(t["v"], np.arange(400.0)), "to_dict") else correlation(t["v"], np.arange(400.0)))
    def work(_):
        r = (detect_trend(t, value_column="v", order_by="t").to_dict(), aggregate_by_period(t, time_column="t", frequency="month", aggregations=[{"column": "v", "fn": "sum", "name": "s"}]).frame.to_dict("list"), correlation(t["v"], np.arange(400.0)).to_dict() if hasattr(correlation(t["v"], np.arange(400.0)), "to_dict") else correlation(t["v"], np.arange(400.0)))
        return json.dumps(r, sort_keys=True, default=str) == json.dumps(ref, sort_keys=True, default=str)
    with cf.ThreadPoolExecutor(4) as ex:
        res = list(ex.map(work, range(16)))
    print(f"C threads trends/statistics: {sum(res)}/{len(res)} identical")

if __name__ == "__main__":
    part_a(); part_b(); part_c()
