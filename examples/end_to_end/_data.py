"""Small deterministic business data shared by the end-to-end examples.

Synthetic only: no real customers, no downloads. Every example imports from
the public ``aidatasetkit`` packages, never from private modules.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def orders(rows: int = 240, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, rows), "D")
    revenue = rng.gamma(3.0, 40.0, rows).round(2)
    cost = (revenue * rng.uniform(0.4, 0.8, rows)).round(2)
    return pd.DataFrame(
        {
            "order_id": np.arange(1, rows + 1),
            "customer_id": rng.integers(1, 41, rows),
            "ordered_at": dates,
            "channel": rng.choice(["web", "store", "partner"], rows),
            "revenue": revenue,
            "cost": cost,
            "currency": "SAR",
        }
    )


def customers(n: int = 40, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 1)
    tenure = rng.integers(1, 60, n)
    support = rng.poisson(2.0, n)
    churn = np.where(tenure < 12, "yes", "no")
    churn[rng.random(n) < 0.1] = "yes"
    return pd.DataFrame(
        {
            "customer_id": np.arange(1, n + 1),
            "region": rng.choice(["north", "south", "east"], n),
            "tenure_months": tenure,
            "support_tickets": support,
            "monthly_spend": rng.normal(120, 30, n).round(2),
            "churn": churn,
        }
    )
