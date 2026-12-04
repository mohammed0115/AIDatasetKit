"""Regenerate example artifacts in memory and compare bytes with committed files."""
import hashlib, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / "examples" / "audit_churn"))
import generate_artifacts as g
from aidatasetkit.evidence import canonical_json, render_report
HERE = ROOT / "examples" / "audit_churn"
frame = pd.read_csv(HERE / "train.csv")
art = g.build_artifact(frame)
payload = art.to_dict()
outs = {
    ("expected_audit_semantic.json" if int(pd.__version__[0]) == 3 else "expected_audit_semantic.pandas2.json"): canonical_json(art.semantic_dict()),
}
if int(pd.__version__[0]) == 3:
    outs["audit.json"] = canonical_json(payload)
    outs["lineage.json"] = canonical_json(art.lineage_dict())
    outs["report.html"] = render_report(payload)
for name, text in sorted(outs.items()):
    committed = (HERE / name).read_bytes()
    new = text.encode("utf-8")
    print(f"{name}: identical={committed == new} sha256={hashlib.sha256(new).hexdigest()}")
print("semantic_fingerprint", art.semantic_fingerprint)
