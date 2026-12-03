import sys, os, json, hashlib, shutil, time
from pathlib import Path
sys.path.insert(0, sys.argv[1]); W = Path(sys.argv[2])
from aidatasetkit.evidence import publish_run, read_current
def tr(name, fn):
    t=time.time()
    try: r = fn(); print(name, "OK", r if not hasattr(r, "run_id") else r.run_id)
    except BaseException as e: print(name, type(e).__name__, str(e)[:200])
    print("   %.2fs" % (time.time()-t))
shutil.rmtree(W, ignore_errors=True); W.mkdir()
o = W/"out"
for bad in ["../escape.txt", "/etc/x", ".hidden", "a/b", "manifest.json", "CURRENT\x00", "..", "a\\..\\b"]:
    tr(f"publish name {bad!r}", lambda: publish_run(o, {bad: "x"}))
print("escape file exists:", (W/"escape.txt").exists())
# runs/ is a pre-planted symlink to a directory outside output
outside = W/"outside"; outside.mkdir()
o2 = W/"out2"; o2.mkdir(); os.symlink(outside, o2/"runs")
tr("publish with runs/ symlinked outside", lambda: publish_run(o2, {"audit.json": "{}"}))
print("   files written outside output dir:", [str(p.relative_to(W)) for p in outside.rglob("*")])
# CURRENT naming traversal run_id
o3 = W/"out3"; o3.mkdir()
(o3/"CURRENT").write_text(json.dumps({"run_id": "../../outside", "manifest_sha256": "0"}))
tr("read_current traversal run_id", lambda: read_current(o3))
# hostile run directory: audit.json symlink to /dev/zero with a manifest naming it (DoS on reader)
o4 = W/"out4"; good = publish_run(o4, {"audit.json": "{}"}); d = o4/"runs"/good.run_id
(d/"audit.json").unlink(); os.symlink("/dev/zero", d/"audit.json")
tr("read_current where audit.json -> /dev/zero", lambda: read_current(o4))
# hostile: symlink to a readable file whose digest attacker precomputed (exfil into verified contents)
o5 = W/"out5"; secret = W/"secret.txt"; secret.write_text("TOP-SECRET-CANARY\n")
r5 = publish_run(o5, {"audit.json": secret.read_bytes()}); d5 = o5/"runs"/r5.run_id
(d5/"audit.json").unlink(); os.symlink(secret, d5/"audit.json")
tr("read_current follows symlinked member", lambda: read_current(o5).text("audit.json").strip())
