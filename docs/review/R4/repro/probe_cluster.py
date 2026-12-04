"""Tiny k-means identity check. Synthetic points only."""
import aidatasetkit
import numpy as np
import pandas as pd

print("FILE", aidatasetkit.__file__)
from aidatasetkit.training import ClusteringRunner

rng = np.random.default_rng(0)
frame = pd.DataFrame(rng.normal(size=(12, 2)), columns=["a", "b"])
result = ClusteringRunner().run(
    frame,
    model="kmeans",
    model_params={"n_clusters": 2, "n_init": 1, "random_state": 0},
    silhouette_row_limit=0,
)
print("LABELS", result.labels.tolist())
print("NAME", result.model_name, "ROWS", result.row_count)
print("EVAL", result.evaluation)
