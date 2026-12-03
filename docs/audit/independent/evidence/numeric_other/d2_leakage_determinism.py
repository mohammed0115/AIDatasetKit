"""§13: (a) ML preprocessing is fitted on training rows only (facade train path);
(b) determinism: same input -> same output bytes across 2 separate processes with
different PYTHONHASHSEED. Oracles: pandas median/mean on the train positions; sha256 of bytes.
Appends rows PV-28..PV-30 to verified_positive.csv (written by d1_positive.py, run d1 first)."""
import sys, os, csv, hashlib, subprocess, warnings
sys.path.insert(0, "/home/mohammed/AIDatasetKit-review")
warnings.simplefilter("ignore")
import numpy as np, pandas as pd
from aidatasetkit import AIDataFacade
HERE = os.path.dirname(os.path.abspath(__file__))
rows = []
rng = np.random.default_rng(4242)
n = 300
x = np.r_[np.full(150, 2.0), np.full(150, 5000.0)] + rng.normal(0, 1, n)
df = pd.DataFrame({"x": x, "z": rng.normal(size=n)})
df.loc[rng.choice(n, 30, replace=False), "x"] = np.nan
df["y"] = np.where(df.z + rng.normal(0, .5, n) > 0, "yes", "no")

def fitted_stats(frame):
    k = AIDataFacade(target="y"); k.load(frame); k.select_model("logistic_regression"); k.train()
    ct = k.training.preprocessor.transformer
    got = {}
    for name, t, cols in ct.transformers_:
        if hasattr(t, "named_steps"):
            for sn, st in t.named_steps.items():
                for attr in ("statistics_", "mean_", "scale_"):
                    if hasattr(st, attr):
                        got[f"{name}.{sn}.{attr}"] = (list(cols), np.asarray(getattr(st, attr), float).tolist())
    return k, got

k, got = fitted_stats(df)
sp = k._split
tr_pos, ev_pos = np.asarray(sp.train_positions), np.asarray(sp.evaluation_positions)
print("split sizes train", len(tr_pos), "eval", len(ev_pos), "disjoint", len(np.intersect1d(tr_pos, ev_pos)) == 0, "cover", len(np.union1d(tr_pos, ev_pos)) == n)
for k_, v in got.items(): print(" fitted", k_, v)
train = df.iloc[tr_pos]
med_tr, med_all = train.x.median(), df.x.median()
imp_x = train.x.fillna(med_tr)
print("oracle train median x", med_tr, "| full-data median x", med_all)
print("oracle train mean of imputed x", imp_x.mean(), "| full-data equivalent", df.x.fillna(med_all).mean())
print("oracle train mean z", train.z.mean(), "| full", df.z.mean())
flat = {}
for k_, (cols, vals) in got.items():
    for c, v in zip(cols, vals): flat[(k_.split(".")[-1], c)] = v
ok_med = np.isclose(flat.get(("statistics_", "x"), np.nan), med_tr, rtol=1e-12) and not np.isclose(med_tr, med_all)
ok_mean = np.isclose(flat.get(("mean_", "x"), np.nan), imp_x.mean(), rtol=1e-12) and np.isclose(flat.get(("mean_", "z"), np.nan), train.z.mean(), rtol=1e-12)
rows.append(("PV-28", "Facade train(): imputer median and scaler mean fitted on training rows only", "pandas median/mean over the split's train positions (differs from full-data value)", "MATCH" if (ok_med and ok_mean) else "MISMATCH", "d2_leakage_determinism.py"))
print("PV-28", ok_med, ok_mean)
# Perturbation: change only evaluation-row features to extreme values; split depends on target only, so the fitted stats must not move.
df2 = df.copy(); df2.loc[df2.index[ev_pos], "x"] = 1e7; df2.loc[df2.index[ev_pos], "z"] = -1e3
k2, got2 = fitted_stats(df2)
same_split = np.array_equal(np.asarray(k2._split.train_positions), tr_pos)
unchanged = same_split and all(np.allclose(got[key][1], got2[key][1], rtol=0, atol=0) for key in got)
rows.append(("PV-29", "Fitted preprocessing unaffected by evaluation-row feature values (perturbation test)", "hand: identical split; fitted statistics bit-identical after eval rows set to 1e7/-1e3", "MATCH" if unchanged else "MISMATCH", "d2_leakage_determinism.py"))
print("PV-29 same_split", same_split, "unchanged", unchanged)
# Determinism across processes
py = sys.executable; child = os.path.join(HERE, "d3_det_child.py")
digests = []
for seed in ("0", "12345"):
    env = dict(os.environ, PYTHONHASHSEED=seed)
    outb = subprocess.run([py, "-I", child], capture_output=True, env=env, timeout=120, check=True).stdout
    digests.append((len(outb), hashlib.sha256(outb).hexdigest()))
print("determinism runs:", digests)
rows.append(("PV-30", "Deterministic outputs: same input -> same bytes (train/evaluate/predict, VIF, descriptive, scoring, financial_trend, detect_trend)", "sha256 of canonical JSON from 2 separate processes, PYTHONHASHSEED 0 vs 12345", "MATCH" if digests[0] == digests[1] and digests[0][0] > 100 else "MISMATCH", "d2_leakage_determinism.py"))
path = os.path.join(HERE, "verified_positive.csv")
existing = [r for r in csv.reader(open(path)) if r and r[0] not in {"PV-28", "PV-29", "PV-30"}]
with open(path, "w", newline="") as fh: csv.writer(fh).writerows(existing + [list(r) for r in rows])
print("appended", [r[0] + ":" + r[3] for r in rows])
