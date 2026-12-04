"""Run load_table(path) in a child with RLIMIT_AS; print JSON outcome + peak RSS."""
import json, subprocess, sys, os

CHILD = r'''
import resource, sys, json, time
cap = int(sys.argv[2])
resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
from aidatasetkit.ingestion import load_table
from pathlib import Path
base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
t = time.perf_counter()
out = {"base_mb": base}
try:
    r = load_table(Path(sys.argv[1]))
    out["result"] = "loaded %s" % (r.frame.shape,)
    out["dtypes"] = sorted({str(d) for d in r.frame.dtypes})
except BaseException as e:
    out["result"] = type(e).__name__
    out["msg"] = str(e)[:200]
    out["limit"] = getattr(e, "limit_name", None)
out["peak_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
out["secs"] = round(time.perf_counter() - t, 2)
print(json.dumps(out))
'''

def run(py, path, cap_mb=1200):
    env = dict(os.environ, PYTHONPATH=os.environ.get("AIDK", "/home/mohammed/AIDatasetKit-r5a"))
    p = subprocess.run([py, "-c", CHILD, str(path), str(cap_mb * 1024 * 1024)],
                       capture_output=True, text=True, env=env, timeout=900)
    if p.returncode != 0:
        return {"result": f"child exit {p.returncode}", "stderr": p.stderr[-400:]}
    return json.loads(p.stdout.strip().splitlines()[-1])

if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1200)))
