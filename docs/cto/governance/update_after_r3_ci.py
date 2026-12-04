"""R3 CI follow-up: record NEW-R3I-003 (found by CI 47337621817). Numbers asserted."""
import collections, csv, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[3]
p = ROOT / "docs/cto/OPEN_FINDINGS_REGISTER.csv"
rows = list(csv.DictReader(p.open(encoding="utf-8")))
assert "NEW-R3I-003" not in {r["finding_id"] for r in rows} and len(rows) == 96
rows.append(dict(finding_id="NEW-R3I-003", severity="P2", release_blocking="NO", status="FIXED",
    planned_wave="R3-integration", affected_capabilities="G1-01;G1-02;G1-26",
    source_location="aidatasetkit/ingestion/loader.py:_read_snapshot (R3-C RV-005 fix)",
    fixed_in_sha="dc5cfc80b3e6af731ffde91f3d36e9560f9ec7d8", verification="tests/unit/test_r3_integration_windows_identity.py; CI 47337621817 (failing) and the next r3-candidate run",
    notes="Regression introduced in R3-C and caught by candidate CI before any merge: on Windows every CSV/TSV load was refused ('changed while it was being read') because os.fstat and os.stat identities were compared. Proposed P2 (every delimited load failed on a supported platform; fail-closed, no wrong data)."))
with p.open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
st = collections.Counter(r["status"] for r in rows)
assert st["FIXED"] == 83 and st["OPEN"] == 11 and st["PARTIALLY_FIXED"] == 2, st
print(dict(st))
