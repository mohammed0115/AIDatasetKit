"""NEW-R4B-001 (P2, statistics): multivariate_summary confuses labels 0 and "0".

Found while checking that ARCH-011 refusals do not fire on library-generated
payloads. Expected: corr(col 0, col "0") = -0.1159 and corr(col 0, y) = 0.0, as
numpy and the same frame with labels "a"/"b" give. Observed: 1.0 and None.
"""
import numpy as np
import pandas as pd

from aidatasetkit.statistics import multivariate_summary

frame = pd.DataFrame({0: np.arange(30) % 5 * 1.0, "0": np.arange(30) % 7 * 1.0, "y": (np.arange(30) % 2) * 1.0})
renamed = frame.set_axis(["a", "b", "y"], axis=1)
print("numpy oracle      :", round(np.corrcoef(frame[0], frame["0"])[0, 1], 4), np.corrcoef(frame[0], frame["y"])[0, 1])
print("labels 0 / '0'    :", multivariate_summary(frame).to_dict()["correlation_matrix"])
print("labels 'a' / 'b'  :", multivariate_summary(renamed).to_dict()["correlation_matrix"])
