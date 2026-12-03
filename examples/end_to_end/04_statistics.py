"""Descriptive statistics and a two-group comparison."""

from _data import customers

from aidatasetkit.statistics import StatisticsEngine, correlation, mann_whitney_u

frame = customers()
spend = StatisticsEngine(frame["monthly_spend"])
summary = spend.describe()
print("mean", round(spend.mean(), 2), "std", round(spend.std(), 2), "n", summary.count)

r = correlation(frame["tenure_months"], frame["monthly_spend"])
print("pearson r", round(float(r), 3))

stayed = frame.loc[frame.churn == "no", "tenure_months"]
left = frame.loc[frame.churn == "yes", "tenure_months"]
test = mann_whitney_u(stayed, left)
print("Mann-Whitney U", test.statistic, "p", round(test.p_value, 4))
print(test.assumptions[-1])  # a small p-value is not proof of causation
assert test.n_a + test.n_b == len(frame)
