"""Child for determinism check: computes a fixed battery of numeric outputs and prints
canonical JSON bytes to stdout. Run twice by d2 under different PYTHONHASHSEED."""
import sys, json, warnings
sys.path.insert(0, "/home/mohammed/AIDatasetKit-review")
warnings.simplefilter("ignore")
import numpy as np, pandas as pd
from aidatasetkit import AIDataFacade
from aidatasetkit import trends as T
from aidatasetkit.statistics import multivariate_summary, StatisticsEngine
from aidatasetkit.segmentation.scoring_inputs import prepare_scoring_inputs
from aidatasetkit.trends.financial import financial_trend
rng = np.random.default_rng(99)
n = 240
df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.gamma(2, 3, n), "c": rng.choice(["p", "q", "r"], n),
                   "t": pd.date_range("2023-01-01", periods=n, freq="D")})
df["y"] = np.where(df.a + 0.2 * df.b + rng.normal(0, 1, n) > 0.6, "yes", "no")
out = {}
k = AIDataFacade(target="y"); k.load(df.drop(columns=["t"])); k.select_model("logistic_regression"); k.train()
ev = k.evaluate(); out["eval"] = {m.name: m.value for m in ev.metrics}
_p = k.predict(df.drop(columns=["t", "y"]).head(30)); out["pred"] = str(getattr(_p, "predictions", _p))
out["mv"] = multivariate_summary(df[["a", "b"]]).vif
out["desc"] = [StatisticsEngine(df.b.to_numpy()).variance(), StatisticsEngine(df.b.to_numpy()).percentile([10, 50, 90]).tolist()]
si = prepare_scoring_inputs(df.assign(id=range(n)), {"a": "higher", "b": "lower"})
out["score"] = si.score({"a": 2, "b": 1})["score"].round(12).tolist()
fin = financial_trend(df.assign(rev=df.b * 10, cost=df.b * 7), time_column="t", frequency="month", revenue_column="rev", cost_column="cost")
out["fin"] = fin.table.astype(object).where(fin.table.notna(), None).to_dict("records")
out["trend"] = T.detect_trend(df, value_column="b", order_by="t").frame.to_dict("records")
sys.stdout.write(json.dumps(out, sort_keys=True, default=str, allow_nan=True))
