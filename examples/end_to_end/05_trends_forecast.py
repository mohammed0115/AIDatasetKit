"""Monthly revenue, margin, trend, forecast and backtest."""

from _data import orders

from aidatasetkit.trends import (
    aggregate_by_period,
    backtest_forecast,
    detect_trend,
    financial_trend,
    forecast,
)

frame = orders()
fin = financial_trend(frame, time_column="ordered_at", frequency="month",
                      revenue_column="revenue", cost_column="cost",
                      currency_column="currency", missing_periods="complete")
print(fin.table[["period", "revenue", "cost", "margin", "margin_ratio"]].head(3))
assert fin.currency == "SAR" and len(fin.table) == 12

monthly = aggregate_by_period(frame, time_column="ordered_at", frequency="month",
                              aggregations=[{"column": "revenue", "fn": "sum", "name": "revenue"}]).frame
monthly = monthly.assign(month=range(len(monthly)))
trend = detect_trend(monthly, value_column="revenue", order_by="month").frame.iloc[0]
print("trend", trend["trend_direction"], round(trend["trend_magnitude"], 2), "(history, not a forecast)")

result = forecast(monthly, value_column="revenue", order_by="month", method="naive",
                  horizon=3, train_cutoff=8)
print(result.frame.tail(3))
evaluation = backtest_forecast(monthly, value_column="revenue", order_by="month",
                               method="naive", horizon=1, min_train=6)
print({k: v for k, v in evaluation.to_dict().get("metrics", {}).items()})
