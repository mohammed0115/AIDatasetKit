"""§13 positive evidence: independent re-execution of a sample of the internal audit's
'Verified correct' reference checks (NUMERICAL_AUDIT.md lines 553-604), on NEW fixtures
(seeds differ from the internal probes). Oracles: numpy, scipy, sklearn, pandas primitives,
fractions.Fraction, hand formulas. Writes verified_positive.csv (rows tagged script=d1_positive.py)."""
import sys, csv, math, warnings, os
sys.path.insert(0, "/home/mohammed/AIDatasetKit-review")
warnings.simplefilter("ignore")
import numpy as np, pandas as pd
from fractions import Fraction
from scipy import stats
from sklearn import metrics as skm
from sklearn.preprocessing import StandardScaler, RobustScaler, MinMaxScaler
from sklearn.linear_model import LinearRegression
from aidatasetkit.statistics import StatisticsEngine, correlation, covariance, ttest_independent, mann_whitney_u, multivariate_summary
from aidatasetkit import trends as T
from aidatasetkit.segmentation import api as S
from aidatasetkit.transform.scaling import fit_table_scaler
from aidatasetkit.evaluation.metrics import evaluate_regression, evaluate_classification
from aidatasetkit.contracts.relationship import RelationshipContract, Cardinality
from aidatasetkit.transform.cross_dataset import cross_dataset_aggregate

rows = []
def check(cid, claim, oracle, lib, ref, rtol=1e-12, atol=0.0):
    lib_a = np.asarray(lib, dtype=float); ref_a = np.asarray(ref, dtype=float)
    ok = lib_a.shape == ref_a.shape and bool(np.allclose(lib_a, ref_a, rtol=rtol, atol=atol, equal_nan=False))
    rows.append((cid, claim, oracle, "MATCH" if ok else "MISMATCH", "d1_positive.py"))
    print(f"{cid} {'MATCH' if ok else 'MISMATCH'} lib={np.round(lib_a, 12).tolist()} ref={np.round(ref_a, 12).tolist()}")

def check_bool(cid, claim, oracle, ok, detail):
    rows.append((cid, claim, oracle, "MATCH" if ok else "MISMATCH", "d1_positive.py"))
    print(f"{cid} {'MATCH' if ok else 'MISMATCH'} {detail}")

rng = np.random.default_rng(20261203)
x = rng.gamma(4.0, 2.5, 83); y = 0.6 * x + rng.normal(0, 3, 83)
e = StatisticsEngine(x)
check("PV-01", "G4-01 variance ddof=1", "numpy var(ddof=1)", e.variance(), np.var(x, ddof=1))
check("PV-02", "G4-01 variance ddof=0", "numpy var(ddof=0)", e.variance(0), np.var(x))
check("PV-03", "G4-01 std ddof=1", "scipy.stats.tstd", e.std(), stats.tstd(x))
check("PV-04", "G4-01 percentiles 5/37.5/95 linear", "numpy percentile(method=linear)", e.percentile([5, 37.5, 95]), np.percentile(x, [5, 37.5, 95]))
check("PV-05", "G4-03 skewness G1 bias-corrected", "scipy.stats.skew(bias=False)", e.skewness(), stats.skew(x, bias=False))
check("PV-06", "G4-03 excess kurtosis bias-corrected", "scipy.stats.kurtosis(bias=False)", e.kurtosis(), stats.kurtosis(x, bias=False))
check("PV-07", "G4-01 geometric mean", "scipy.stats.gmean", e.geometric_mean(), stats.gmean(x))
big = 1e9 + np.array([0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
fr = [Fraction(float(v)) for v in big]; m = sum(fr) / len(fr); exact_var = sum((v - m) ** 2 for v in fr) / (len(fr) - 1)
check("PV-08", "Stability: variance with 1e9 offset", "exact fractions.Fraction variance of stored float64", StatisticsEngine(big).variance(), float(exact_var), rtol=1e-9)
check("PV-09", "G4-04 Pearson", "scipy.stats.pearsonr", correlation(x, y), stats.pearsonr(x, y).statistic)
check("PV-10", "G4-04 Spearman", "scipy.stats.spearmanr", correlation(x, y, method="spearman"), stats.spearmanr(x, y).statistic)
check("PV-11", "G4-04 Kendall tau-b", "scipy.stats.kendalltau", correlation(x, y, method="kendall"), stats.kendalltau(x, y).statistic)
check("PV-12", "G4-05 covariance ddof=1", "numpy cov", covariance(x, y), np.cov(x, y, ddof=1)[0, 1])
a = rng.normal(0, 1, 15); b = rng.normal(0.9, 2.5, 27)
r = ttest_independent(a, b); s = stats.ttest_ind(a, b, equal_var=False)
va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b); th = (a.mean() - b.mean()) / math.sqrt(va + vb)
dfw = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)); ph = 2 * stats.t.sf(abs(th), dfw)
check("PV-13", "G4-09 Welch t default (stat,p)", "scipy ttest_ind(equal_var=False) + hand Welch-Satterthwaite", [r.statistic, r.p_value], [th, ph], rtol=1e-10)
r = ttest_independent(a, b, equal_var=True); s = stats.ttest_ind(a, b)
check("PV-14", "G4-09 Student t equal_var=True", "scipy ttest_ind", [r.statistic, r.p_value], [s.statistic, s.pvalue])
ma = [3, 1, 4, 1, 5, 9, 2, 6]; mb = [5, 3, 5, 8, 9, 7, 9, 3, 2]
r = mann_whitney_u(ma, mb); s = stats.mannwhitneyu(ma, mb)
check("PV-15", "G4-09 Mann-Whitney with ties", "scipy mannwhitneyu", [r.statistic, r.p_value], [s.statistic, s.pvalue])
r = mann_whitney_u([1.5, 2.5, 3.5, 7.0], [4.0, 5.0, 6.0, 8.0]); s = stats.mannwhitneyu([1.5, 2.5, 3.5, 7.0], [4.0, 5.0, 6.0, 8.0], method="exact")
check("PV-16", "G4-09 Mann-Whitney small exact", "scipy mannwhitneyu(method=exact)", [r.statistic, r.p_value], [s.statistic, s.pvalue])
mv = pd.DataFrame({"a": x, "b": y, "c": rng.normal(size=83) + 0.3 * x})
vif = dict(multivariate_summary(mv).vif)
ref = []
for col in ["a", "b", "c"]:
    o = mv.drop(columns=[col]); r2 = LinearRegression().fit(o, mv[col]).score(o, mv[col]); ref.append(1 / (1 - r2))
check("PV-17", "G4-08 VIF non-degenerate", "sklearn LinearRegression R^2 -> 1/(1-R^2)", [vif["a"], vif["b"], vif["c"]], ref, rtol=1e-9)
pr = [7, 3, 3, 9, 1, 7, 7]
check("PV-18", "G6-09 percentile ranks", "scipy percentileofscore(kind=rank)", S.percentile_ranks(pr), [stats.percentileofscore(pr, v, kind="rank") for v in pr])
wx = rng.normal(50, 10, 40); ww = rng.uniform(0.1, 5, 40)
check("PV-19", "G6-10 weighted mean", "numpy average(weights)", S.weighted_metric(wx, ww).value, np.average(wx, weights=ww))
yv = np.array([31, 29, 35, 38, 33, 41, 44, 40, 47, 52, 49, 55, 58.0])
f = pd.DataFrame({"t": range(len(yv)), "v": yv})
bt = T.backtest_forecast(f, value_column="v", order_by="t", method="naive", horizon=1)
check("PV-20", "G5-15 backtest naive h=1 MAE/RMSE/MAPE", "sklearn MAE / root_mean_squared_error / MAPE*100 on y[1:] vs y[:-1]",
      [bt.mae, bt.rmse, bt.mape, bt.valid_evaluation_count], [skm.mean_absolute_error(yv[1:], yv[:-1]), skm.root_mean_squared_error(yv[1:], yv[:-1]), 100 * skm.mean_absolute_percentage_error(yv[1:], yv[:-1]), 12])
sn = T.seasonal_naive_forecast(f, value_column="v", order_by="t", horizon=6, train_cutoff=12, seasonal_period=4)
T_, m_ = 12, 4; hand = [yv[T_ + h - m_ * ((h - 1) // m_ + 1)] for h in range(1, 7)]
check("PV-21", "G5-15 seasonal naive m=4 h=6", "hand formula y[T+h-m(floor((h-1)/m)+1)] (Hyndman & Athanasopoulos)", sn.frame.forecast_value.tolist(), hand)
f2 = f.copy(); f2.loc[9:, "v"] = -1e6
check("PV-22", "G5-15 no future leakage past cutoff", "hand: forecast equals y[cutoff] and is unchanged when future rows change",
      T.naive_forecast(f2, value_column="v", order_by="t", horizon=3, train_cutoff=8).frame.forecast_value.tolist(), [yv[8]] * 3)
d = pd.DataFrame({"x": [2.0, 3, 5, 7, 11, 13, 200]})
outs = []
for meth, sk in [("standard", StandardScaler()), ("robust", RobustScaler()), ("minmax", MinMaxScaler())]:
    out, _ = S.scale_frame(d, ["x"], method=meth); outs.append(np.max(np.abs(out.x.to_numpy() - sk.fit_transform(d[["x"]]).ravel())))
check("PV-23", "G6-08/G3-05 standard/robust/minmax scaling", "sklearn StandardScaler/RobustScaler/MinMaxScaler (max abs diff)", outs, [0, 0, 0], rtol=0, atol=1e-12)
tr = pd.DataFrame({"x": [4.0, 8, 15, 16, 23, 42]}); te = pd.DataFrame({"x": [-10.0, 0, 100]})
sc = fit_table_scaler(tr, ["x"], method="standard")
check("PV-24", "G3-05 scaler fit on train, applied to test (no leakage)", "sklearn StandardScaler().fit(train).transform(test)", sc.transform(te).x.tolist(), StandardScaler().fit(tr).transform(te).ravel())
yt = rng.normal(size=70); yp = yt + rng.normal(0, 0.4, 70)
rep = {mm.name: mm.value for mm in evaluate_regression(yt, yp).metrics}
print(" regression metric names:", sorted(rep))
check("PV-25", "ML regression MAE/MSE/RMSE/R2", "sklearn mean_absolute_error/mean_squared_error/root_mean_squared_error/r2_score",
      [rep["mae"], rep["mse"], rep["rmse"], rep["r2"]], [skm.mean_absolute_error(yt, yp), skm.mean_squared_error(yt, yp), skm.root_mean_squared_error(yt, yp), skm.r2_score(yt, yp)])
ct = rng.integers(0, 4, 90); cp = np.where(rng.random(90) < 0.6, ct, rng.integers(0, 4, 90))
rep = {mm.name: mm.value for mm in evaluate_classification(ct, cp, class_count=4).metrics}
print(" classification metric names:", sorted(rep))
keys = ["accuracy", "precision", "recall", "f1"]
check("PV-26", "ML classification accuracy + macro P/R/F1 (4 classes)", "sklearn accuracy_score / precision/recall/f1(average=macro)",
      [rep[k] for k in keys], [skm.accuracy_score(ct, cp), skm.precision_score(ct, cp, average="macro"), skm.recall_score(ct, cp, average="macro"), skm.f1_score(ct, cp, average="macro")][:len(keys)])
print(" keys used:", keys)
cust = pd.DataFrame({"cid": [1, 2, 3], "region": ["N", "S", "N"]}); orders = pd.DataFrame({"cid": [1, 1, 2, 3, 3, 3], "amount": [5.0, 7, 11, 13, 17, 19]})
c = RelationshipContract(left_on=("cid",), right_on=("cid",), cardinality=Cardinality.ONE_TO_MANY, duplicate_keys="allow")
r = cross_dataset_aggregate(cust, orders, c, group_by=["region"], aggregations=[{"column": "amount", "fn": "sum", "name": "rev"}], fact_side="right")
ref = cust.merge(orders, on="cid").groupby("region").amount.sum()
check("PV-27", "G7 1:m join row count and fact-side group totals", "pandas merge + groupby sum", [r.metrics["joined_row_count"], *r.frame.rev.tolist()], [len(cust.merge(orders, on="cid")), *ref.tolist()])

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "verified_positive.csv"), "w", newline="") as fh:
    wr = csv.writer(fh); wr.writerow(["check_id", "claim", "oracle", "result", "script"]); wr.writerows(rows)
print("rows written:", len(rows), "MATCH:", sum(r[3] == "MATCH" for r in rows))
