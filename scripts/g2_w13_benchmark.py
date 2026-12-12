"""Gen II W13 benchmark: every new algorithm on representative public or synthetic data.

Each cell runs in a fresh subprocess so its peak RSS (ru_maxrss of the child) is its own. Supervised models
run through ``cross_validate`` (5 folds, preprocessing fitted per fold); the decomposition, clustering and
anomaly tools on their own. Data: scikit-learn's bundled breast-cancer (569 x 30, binary) and diabetes
(442 x 10, regression) tables, the digits (1,797 x 64) and synthetic sets built here with a fixed seed.

Usage: python scripts/g2_w13_benchmark.py [--json out.json]   (prints a Markdown table)
"""
from __future__ import annotations

import json
import resource
import subprocess
import sys

CELLS = [
    # (label, dataset, kind, name)
    *[(m, "breast_cancer", "classify", m) for m in (
        "logistic_regression", "svc", "linear_svc", "elastic_net_logistic_classifier",
        "hist_gradient_boosting", "xgboost", "lightgbm", "catboost")],
    *[(m, "diabetes", "regress", m) for m in (
        "linear_regression", "svr", "elastic_net", "lasso", "hist_gradient_boosting",
        "xgboost", "lightgbm", "catboost")],
    ("kmeans k=3", "blobs", "cluster", "kmeans"),
    ("gaussian_mixture (BIC)", "blobs", "cluster", "gaussian_mixture"),
    ("pca", "digits", "decompose", "pca"),
    ("ica (10)", "digits", "decompose", "ica"),
    ("tsne", "digits", "decompose", "tsne"),
    ("umap", "digits", "decompose", "umap"),
    ("logistic + pca 95% in CV", "digits", "classify_pca", "logistic_regression"),
    ("isolation_forest", "planted", "anomaly", "isolation_forest"),
    ("autoencoder", "planted", "anomaly", "autoencoder"),
]

CHILD = r'''
import json, sys, time, warnings, numpy as np, pandas as pd
warnings.simplefilter("ignore")
dataset, kind, name = sys.argv[1:4]
from sklearn import datasets
def table(loader):
    b = loader(as_frame=True); return b.frame.rename(columns={b.frame.columns[-1]: "target"})
if dataset == "breast_cancer": frame = table(datasets.load_breast_cancer)
elif dataset == "diabetes": frame = table(datasets.load_diabetes)
elif dataset == "digits": frame = table(datasets.load_digits)
elif dataset == "blobs":
    X, _ = datasets.make_blobs(n_samples=3000, centers=3, n_features=4, random_state=0)
    frame = pd.DataFrame(X, columns=list("abcd"))
else:
    rng = np.random.RandomState(0); base = rng.randn(5000, 3)
    frame = pd.DataFrame({"a": base[:, 0], "b": base[:, 0] * .9 + base[:, 1] * .3, "c": base[:, 1],
                          "d": base[:, 1] * .8 + base[:, 2] * .2, "e": base[:, 2]})
    planted = rng.choice(5000, 50, replace=False); frame.loc[planted, "c"] += rng.choice([-8., 8.], 50)
    truth = np.zeros(5000, int); truth[planted] = 1
import aidatasetkit as a
t0 = time.perf_counter()
if kind in ("classify", "regress", "classify_pca"):
    from aidatasetkit.preprocessing import PreprocessingConfig
    cfg = PreprocessingConfig(decomposition="pca", n_components=0.95) if kind == "classify_pca" else None
    metric = "r2" if kind == "regress" else "f1" if dataset == "breast_cancer" else "accuracy"
    kw = dict(positive_label=1) if dataset == "breast_cancer" else {}
    r = a.cross_validate(frame, target="target", model=name, n_splits=5, metrics=[metric],
                         task="regression" if kind == "regress" else "classification",
                         preprocessing_config=cfg, **kw)
    score = f"{metric} {r.summary_for(metric).mean:.3f} +/- {r.summary_for(metric).std:.3f}"
elif kind == "cluster":
    from aidatasetkit.training.clustering import ClusteringRunner
    from sklearn.metrics import adjusted_rand_score
    _, labels = datasets.make_blobs(n_samples=3000, centers=3, n_features=4, random_state=0)
    r = ClusteringRunner().run(frame, model=name, model_params={"n_clusters": 3} if name == "kmeans" else None)
    score = f"ARI {adjusted_rand_score(labels, r.labels):.3f}, k={r.n_clusters}"
elif kind == "decompose":
    from aidatasetkit import decomposition as d
    X = frame.drop(columns=["target"])
    if name == "pca":
        r = d.pca(X); score = f"95% at {r.n_components_95} of 64 components"
    else:
        from sklearn.metrics import silhouette_score
        r = {"ica": lambda: d.ica(X, n_components=10), "tsne": lambda: d.tsne_embedding(X),
             "umap": lambda: d.umap_embedding(X)}[name]()
        score = f"silhouette of digit labels {silhouette_score(r.embedding[:, :2], frame['target']):.3f}"
else:
    from sklearn.metrics import roc_auc_score
    from aidatasetkit.anomaly import detect_anomalies
    r = detect_anomalies(frame, method=name, contamination=0.01)
    score = f"AUROC {roc_auc_score(truth, r.scores):.3f}"
print(json.dumps({"score": score, "seconds": round(time.perf_counter() - t0, 2)}))
'''


def run(dataset: str, kind: str, name: str) -> dict:
    proc = subprocess.run([sys.executable, "-c", CHILD, dataset, kind, name],
                          capture_output=True, text=True, timeout=1800)
    rss_mb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    if proc.returncode:
        return {"score": "failed: " + proc.stderr.strip().splitlines()[-1][:120], "seconds": None, "rss_mb": None}
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    result["rss_mb"] = round(rss_mb)
    return result


def main() -> None:
    rows = []
    print("| Algorithm | Data | Score | Time (s) | Peak RSS (MB) |\n|---|---|---|---:|---:|")
    for label, dataset, kind, name in CELLS:
        # ru_maxrss of RUSAGE_CHILDREN is the max over all children so far: run each cell in
        # its own grandchild so the number is per cell.
        proc = subprocess.run([sys.executable, __file__, "--one", dataset, kind, name],
                              capture_output=True, text=True, timeout=2000)
        cell = json.loads(proc.stdout.strip().splitlines()[-1])
        rows.append({"algorithm": label, "data": dataset, **cell})
        print(f"| {label} | {dataset} | {cell['score']} | {cell['seconds']} | {cell['rss_mb']} |", flush=True)
    if "--json" in sys.argv:
        json.dump(rows, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=2)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--one"]:
        print(json.dumps(run(*sys.argv[2:5])))
    else:
        main()
