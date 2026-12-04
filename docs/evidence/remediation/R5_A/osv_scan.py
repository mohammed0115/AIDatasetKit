"""Scan every pin of a lock file against OSV (api.osv.dev querybatch), with retries.

Usage: python osv_scan.py constraints/locks/minimum-py311.txt > out.json
Standard library only. Prints JSON: scan time, per-package vulnerability ids
(with aliases and fixed versions for PyPI ranges).
"""
import datetime, json, re, sys, time, urllib.request

def post(url, payload):
    body = json.dumps(payload).encode()
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, body, {"Content-Type": "application/json", "User-Agent": "lock-scan/1"})
            return json.load(urllib.request.urlopen(req, timeout=20))
        except Exception as error:
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))

def get(url):
    for attempt in range(5):
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "lock-scan/1"}), timeout=20))
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 * (attempt + 1))

pins = []
for line in open(sys.argv[1], encoding="utf-8"):
    m = re.match(r"^([A-Za-z0-9][A-Za-z0-9_.-]*)==([^\s;\\]+)", line)
    if m:
        pins.append((m.group(1), m.group(2)))
started = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
result = post("https://api.osv.dev/v1/querybatch",
              {"queries": [{"package": {"name": n, "ecosystem": "PyPI"}, "version": v} for n, v in pins]})
findings = {}
for (name, version), entry in zip(pins, result["results"]):
    for vuln in entry.get("vulns", []):
        detail = get(f"https://api.osv.dev/v1/vulns/{vuln['id']}")
        fixed = sorted({ev["fixed"] for aff in detail.get("affected", []) if aff.get("package", {}).get("name", "").lower() == name.lower()
                        for rng in aff.get("ranges", []) for ev in rng.get("events", []) if "fixed" in ev})
        findings.setdefault(f"{name}=={version}", []).append(
            {"id": vuln["id"], "aliases": detail.get("aliases", []), "fixed": fixed, "summary": detail.get("summary", "")[:160]})
print(json.dumps({"scanner": "OSV api.osv.dev v1 querybatch", "lock": sys.argv[1], "scan_time_utc": started,
                  "packages_scanned": len(pins), "vulnerable_packages": len(findings), "findings": findings}, indent=1))
