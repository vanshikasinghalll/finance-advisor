"""Monthly expense forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from .data_processing import to_monthly_totals


def train_and_predict_next_month(df: pd.DataFrame) -> dict:
    monthly = to_monthly_totals(df)
    if len(monthly) < 2:
        return {
            "prediction": None,
            "message": "Need at least two months of data to forecast next month.",
            "monthly_df": monthly,
        }

    monthly = monthly.reset_index(drop=True)
    monthly["MonthIndex"] = np.arange(len(monthly))

    X = monthly[["MonthIndex"]]
    y = monthly["MonthlyTotal"]

    model = LinearRegression()
    model.fit(X, y)

    next_idx = np.array([[len(monthly)]])
    predicted_value = float(model.predict(next_idx)[0])
    predicted_value = max(0.0, predicted_value)

    next_month = (monthly["Month"].max() + pd.offsets.MonthBegin(1)).to_pydatetime()

    return {
        "prediction": round(predicted_value, 2),
        "next_month": next_month,
        "monthly_df": monthly[["Month", "MonthlyTotal"]],
        "message": "Forecast generated using linear regression.",
    }
