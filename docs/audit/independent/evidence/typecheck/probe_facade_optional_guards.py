"""Independent check of the 23 facade Optional rows (mypy arg-type/index on DataFrame|None, str|None).
(1) Static: for each flagged line, name the self._<attr> it uses and show the guard that precedes it in the
same method (self._require(self._attr...) or an explicit None check / a stage guard).
(2) Runtime: every public stepping method on (a) a fresh facade and (b) a loaded-but-unsplit/untrained
facade must raise a library WorkflowStateError/AIDatasetKitError, never a raw TypeError/KeyError/AttributeError."""
import ast, re, pathlib, sys
import aidatasetkit.facade.facade as F
src = pathlib.Path(F.__file__).read_text().splitlines()
raw = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "mypy_raw.out")
lines = sorted({int(m.group(1)) for m in re.finditer(r"facade/facade\.py:(\d+): error: .*(?:\| None)", pathlib.Path("mypy_raw.out").read_text())})
tree = ast.parse("\n".join(src))
funcs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]
def enclosing(l):
    c = [f for f in funcs if f.lineno <= l <= f.end_lineno]; return min(c, key=lambda f: f.end_lineno - f.lineno)
unguarded = 0
for l in lines:
    f = enclosing(l); body = src[f.lineno - 1:l]
    attrs = sorted(set(re.findall(r"self\.(_[a-z_]+)\b", src[l - 1])) - {"_require", "_config", "_registry"})
    res = []
    for a in attrs:
        pat = rf"_require\(\s*self\.{a}\b|self\.{a} is None" + (r"|_require_supervised\(" if a == "_target" else "")
        g = [i + f.lineno for i, t in enumerate(body[:-1]) if re.search(pat, t)]
        if not g:  # multi-line _require( ... self._attr
            g = [i + f.lineno for i, t in enumerate(body[:-1]) if f"self.{a}" in t and any("_require(" in body[j] for j in range(max(0, i - 2), i + 1))]
        res.append(f"{a}:guard@{g[0] if g else 'NONE'}")
        unguarded += 0 if g else 1
    helper = f.name.startswith("_")
    if helper:
        unguarded -= sum(1 for r in res if r.endswith("NONE"))
        callers = sorted({enclosing(i + 1).name for i, t in enumerate(src) if f"self.{f.name}(" in t})
    print(f"line {l} in {f.name}(): {', '.join(res) or 'no self._ attr on line (operand bound from guarded local)'}"
          + (f"  [private helper; only called from {callers}]" if helper else ""))
print("static unguarded attributes:", unguarded)

import pandas as pd, numpy as np
from aidatasetkit import AIDataFacade
from aidatasetkit.core.exceptions import AIDatasetKitError
rng = np.random.default_rng(0)
df = pd.DataFrame({"x": rng.normal(size=60), "z": rng.integers(0, 3, 60), "y": rng.integers(0, 2, 60)})
calls = ["profile", "statistics", "check_quality", "verdict", "prepare", "compare_models", "train", "evaluate",
         "evaluate_final", "predict_test", "final_evaluation", "training", "comparison", "cluster"]
def states():
    yield "fresh supervised", AIDataFacade(target="y")
    f = AIDataFacade(target="y"); f.load(df); yield "loaded no test", f
    yield "fresh clustering", AIDataFacade(task="clustering")
    f = AIDataFacade(task="clustering"); f.load(df.drop(columns="y")); yield "clustering loaded", f
raw_hits = 0
for name, fac in states():
    for c in calls:
        try:
            r = getattr(fac, c); r = (r("kmeans") if c == "cluster" else r()) if callable(r) else r; out = "ok"
        except AIDatasetKitError as e: out = type(e).__name__
        except Exception as e: out = f"RAW {type(e).__name__}: {str(e)[:60]}"; raw_hits += 1
        print(f"{name:18s} {c:16s} -> {out}")
print("raw builtin errors:", raw_hits)
