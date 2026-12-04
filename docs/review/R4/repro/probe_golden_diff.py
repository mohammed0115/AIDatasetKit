"""Show why a fresh example artifact differs from the committed illustration."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path("/home/mohammed/AIDatasetKit-r4review")
sys.path.insert(0, str(ROOT / "examples" / "audit_churn"))
import generate_artifacts as g
from aidatasetkit.evidence import canonical_json, render_report

HERE = ROOT / "examples" / "audit_churn"
frame = pd.read_csv(HERE / "train.csv")
art = g.build_artifact(frame)
fresh = json.loads(canonical_json(art.to_dict()))
committed = json.loads((HERE / "audit.json").read_text(encoding="utf-8"))


def walk(left, right, path):
    if type(left) is not type(right):
        print("TYPE", path, type(left).__name__, type(right).__name__)
        return
    if isinstance(left, dict):
        for key in sorted(set(left) | set(right)):
            if key not in left or key not in right:
                print("KEY", path + "." + str(key), key in left, key in right)
            else:
                walk(left[key], right[key], path + "." + str(key))
        return
    if isinstance(left, list):
        if len(left) != len(right):
            print("LEN", path, len(left), len(right))
        for index, (a, b) in enumerate(zip(left, right)):
            walk(a, b, f"{path}[{index}]")
        return
    if left != right:
        print("VAL", path)
        print("  committed", repr(left)[:180])
        print("  fresh    ", repr(right)[:180])


walk(committed, fresh, "$")
html_new = render_report(fresh)
html_old = (HERE / "report.html").read_text(encoding="utf-8")
print("HTML_LEN", len(html_old), len(html_new))
