"""§14 locale and process timezone: the same Arabic CSV audited under LC_ALL=C / C.UTF-8 / en_US / ar_SA,
PYTHONUTF8=0/1 and TZ=UTC / Asia/Riyadh / America/New_York must give the same audit.json content
(after removing run-volatile fields). Oracle: byte equality of the canonicalised payloads.
Each run is a separate bounded subprocess; nothing outside a temporary directory is written."""
import json, os, pathlib, subprocess, sys, tempfile, hashlib

tmp = pathlib.Path(tempfile.mkdtemp(prefix="cap-locale-"))
csv = tmp / "data.csv"
rows = ["المعرف,المدينة,المبلغ,التاريخ,الهدف"]
cities = ["الخرطوم", "أم درمان", "بحري", "Zürich", "İstanbul"]
for i in range(60):
    rows.append(f"{i},{cities[i % 5]},{(i * 37) % 101 + 0.5},2024-03-{(i % 28) + 1:02d},{i % 2}")
csv.write_text("\n".join(rows) + "\n", encoding="utf-8")

VOLATILE = {"created_at", "run_id", "environment", "python_version", "platform", "elapsed", "duration"}
def scrub(x):
    if isinstance(x, dict):
        return {k: scrub(v) for k, v in x.items() if k not in VOLATILE}
    if isinstance(x, list):
        return [scrub(v) for v in x]
    return x

variants = [
    {"LC_ALL": "C", "TZ": "UTC"},
    {"LC_ALL": "C.UTF-8", "TZ": "UTC"},
    {"LC_ALL": "en_US.UTF-8", "TZ": "America/New_York"},
    {"LC_ALL": "ar_SA.UTF-8", "TZ": "Asia/Riyadh"},
    {"LC_ALL": "ar_SA.UTF-8", "TZ": "Asia/Riyadh", "PYTHONUTF8": "1"},
    {"LC_ALL": "C", "TZ": "Pacific/Kiritimati", "PYTHONUTF8": "0", "PYTHONIOENCODING": "ascii"},
]
digests = {}
for i, extra in enumerate(variants):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LC_", "LANG", "PYTHON"))}
    env.update(extra)
    out = tmp / f"out{i}"
    code = ("import sys; from aidatasetkit.cli.main import main; "
            f"sys.exit(main(['audit', {str(csv)!r}, '--target', 'الهدف', '--output', {str(out)!r}, '--fail-on', 'never']))")
    p = subprocess.run([sys.executable, "-I", "-B", "-c", code], env=env, capture_output=True, timeout=120)
    audits = sorted(out.glob("runs/*/audit.json"))
    if p.returncode != 0 or not audits:
        print(f"{extra}: rc={p.returncode} stderr={p.stderr.decode('utf-8', 'replace')[-300:]}")
        continue
    payload = scrub(json.loads(audits[0].read_text(encoding="utf-8")))
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    d = hashlib.sha256(blob).hexdigest()[:16]
    digests[d] = digests.get(d, []) + [extra]
    has_ar = "المدينة" in blob.decode("utf-8")
    print(f"{extra}: rc=0 scrubbed-audit sha256[:16]={d} arabic_header_preserved={has_ar} stdout_bytes={len(p.stdout)}")
print("distinct scrubbed audit payloads:", len(digests))
if len(digests) > 1:
    keys = list(digests)
    print("variants per payload:", {k: len(v) for k, v in digests.items()})
