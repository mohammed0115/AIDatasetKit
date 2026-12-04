"""R7: re-run every probe under docs/audit/independent/evidence/ against the candidate tree.

The frozen audit folder is never written: it is copied to a scratch *mirror* of the repo
(docs/audit copied, every other top-level entry symlinked) so probes that locate the repo
by ``parents[5]`` or sibling files still work, and the audit's hard-coded review-tree path
(``/home/mohammed/AIDatasetKit-review``) is rewritten to this checkout in the copies only:
the first R7 run missed both and ran 15 probes against the frozen review tree. Each probe
runs one at a time in a subprocess (memory-capped, 180 s timeout) with PYTHONPATH set
to the candidate, and its stdout/stderr is stored under docs/evidence/remediation/R7/probes/
next to the audit's original output, for side-by-side review.
usage: python scripts/r7_rerun_audit_probes.py [--python PY] [--only SUBSTR]
"""
import argparse, json, os, pathlib, shutil, subprocess, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "docs/audit/independent/evidence"
OUT = ROOT / "docs/evidence/remediation/R7/probes"
SKIP = {"common.py", "build_status.py", "cap_check.py"}  # helpers / builders, not probes
REVIEW_TREE = "/home/mohammed/AIDatasetKit-review"
CAP = """import resource,runpy,sys;resource.setrlimit(resource.RLIMIT_AS,(1536*2**20,)*2);sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name='__main__')"""

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--python", default=sys.executable); ap.add_argument("--only", default="")
    a = ap.parse_args()
    mirror = pathlib.Path.home() / ".cache/aidk-r7-mirror"
    shutil.rmtree(mirror, ignore_errors=True); (mirror / "docs").mkdir(parents=True)
    for e in ROOT.iterdir():
        if e.name not in ("docs", ".git"):
            (mirror / e.name).symlink_to(e)
    for e in (ROOT / "docs").iterdir():
        if e.name != "audit":
            (mirror / "docs" / e.name).symlink_to(e)
    shutil.copytree(ROOT / "docs/audit", mirror / "docs/audit", symlinks=False)
    scratch = mirror / "docs/audit/independent/evidence"
    rewritten = []
    for f in scratch.rglob("*.py"):
        text = f.read_text(encoding="utf-8")
        if REVIEW_TREE in text:
            f.write_text(text.replace(REVIEW_TREE, str(ROOT)), encoding="utf-8")
            rewritten.append(str(f.relative_to(scratch)))
    env = dict(os.environ, PYTHONPATH=str(ROOT), MPLBACKEND="Agg")
    results = []
    for probe in sorted(scratch.rglob("*.py")):
        rel = probe.relative_to(scratch)
        if probe.name in SKIP or "_fixtures" in rel.parts or a.only not in str(rel):
            continue
        t = time.time()
        try:
            cp = subprocess.run([a.python, "-c", CAP, str(probe)], cwd=probe.parent, env=env,
                                capture_output=True, text=True, timeout=180)
            rc, text = cp.returncode, cp.stdout + ("\n--- stderr ---\n" + cp.stderr if cp.stderr.strip() else "")
        except subprocess.TimeoutExpired as e:
            rc, text = "timeout", (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        dest = OUT / rel.with_suffix(".r7.out"); dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")
        results.append({"probe": str(rel), "rc": rc, "seconds": round(time.time() - t, 2),
                        "review_path_rewritten": str(rel) in rewritten})
        print(f"{str(rel):70s} rc={rc} {time.time()-t:.1f}s", flush=True)
    (OUT / "summary.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    shutil.rmtree(mirror, ignore_errors=True)
    print(len(results), "probes;", sum(r["rc"] == 0 for r in results), "rc=0")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
