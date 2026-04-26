"""AI-centric analytics for finance advisor."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.linear_model import LinearRegression

from .data_processing import to_monthly_totals


def _monthly_features(df: pd.DataFrame, income: float) -> pd.DataFrame:
    data = df.copy()
    data["Month"] = data["Date"].dt.to_period("M").dt.to_timestamp()

    monthly_total = data.groupby("Month", as_index=False)["Amount"].sum()
    monthly_total = monthly_total.rename(columns={"Amount": "MonthlyTotal"})

    monthly_savings = (
        data[data["Category"] == "Savings"]
        .groupby("Month", as_index=False)["Amount"]
        .sum()
        .rename(columns={"Amount": "SavingsAmount"})
    )

    monthly_unique_categories = (
        data.groupby("Month", as_index=False)["Category"]
        .nunique()
        .rename(columns={"Category": "CategoryCount"})
    )

    merged = monthly_total.merge(monthly_savings, on="Month", how="left").merge(
        monthly_unique_categories, on="Month", how="left"
    )
    merged["SavingsAmount"] = merged["SavingsAmount"].fillna(0.0)
    merged["SavingsRate"] = merged["SavingsAmount"] / max(income, 1.0)
    merged["SpendToIncome"] = merged["MonthlyTotal"] / max(income, 1.0)
    merged["MonthIndex"] = np.arange(len(merged))
    return merged


def ai_forecast(df: pd.DataFrame) -> dict:
    monthly = to_monthly_totals(df).reset_index(drop=True)
    if len(monthly) < 2:
        return {
            "prediction": None,
            "next_month": None,
            "monthly_df": monthly,
            "message": "Need at least two months of data for AI forecast.",
        }

    monthly["MonthIndex"] = np.arange(len(monthly))
    X = monthly[["MonthIndex"]]
    y = monthly["MonthlyTotal"]

    lin_model = LinearRegression()
    lin_model.fit(X, y)

    rf_model = RandomForestRegressor(n_estimators=300, random_state=42)
    rf_model.fit(X, y)

    next_features = pd.DataFrame({"MonthIndex": [len(monthly)]})
    pred_lr = float(lin_model.predict(next_features)[0])
    pred_rf = float(rf_model.predict(next_features)[0])
    prediction = max(0.0, (pred_lr + pred_rf) / 2.0)
    next_month = (monthly["Month"].max() + pd.offsets.MonthBegin(1)).to_pydatetime()

    return {
        "prediction": round(prediction, 2),
        "next_month": next_month,
        "monthly_df": monthly[["Month", "MonthlyTotal"]],
        "message": "Forecast generated with an ensemble of Linear Regression + Random Forest.",
    }


def detect_spending_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) < 8:
        out = df.copy()
        out["IsAnomaly"] = False
        out["AnomalyScore"] = 0.0
        return out

    data = df.copy()
    category_codes = pd.Categorical(data["Category"]).codes
    day_of_month = data["Date"].dt.day
    features = np.column_stack([data["Amount"].to_numpy(), category_codes, day_of_month.to_numpy()])

    model = IsolationForest(contamination=0.12, random_state=42)
    pred = model.fit_predict(features)
    scores = model.decision_function(features)

    data["IsAnomaly"] = pred == -1
    data["AnomalyScore"] = scores
    return data


def ai_financial_score(df: pd.DataFrame, income: float) -> dict:
    monthly = _monthly_features(df, income)
    if monthly.empty:
        return {"score": 0, "label": "Insufficient data", "monthly_features": monthly}

    feature_cols = ["MonthlyTotal", "SavingsAmount", "SavingsRate", "SpendToIncome", "CategoryCount"]
    n_clusters = 3 if len(monthly) >= 3 else max(1, len(monthly))

    if n_clusters == 1:
        spend_ratio = float(monthly["SpendToIncome"].iloc[-1])
        score = int(max(0, min(100, round((1.2 - spend_ratio) * 60 + 40))))
        label = "Stable"
        return {"score": score, "label": label, "monthly_features": monthly}

    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    monthly["Cluster"] = model.fit_predict(monthly[feature_cols])

    centers = pd.DataFrame(model.cluster_centers_, columns=feature_cols)
    # Best cluster has high savings and lower spend-to-income.
    centers["ClusterHealth"] = (centers["SavingsRate"] * 100) - (centers["SpendToIncome"] * 60)
    cluster_rank = centers["ClusterHealth"].rank(method="min")

    latest_cluster = int(monthly.iloc[-1]["Cluster"])
    cluster_score = float(cluster_rank.iloc[latest_cluster] / cluster_rank.max())
    score = int(max(0, min(100, round(cluster_score * 100))))

    label = "Strong" if score >= 80 else "Moderate" if score >= 60 else "At Risk"
    return {"score": score, "label": label, "monthly_features": monthly}


def ai_recommendations(
    df: pd.DataFrame,
    income: float,
    score: int,
    predicted_spending: float | None,
    anomaly_df: pd.DataFrame,
) -> list[str]:
    recs: list[str] = []

    category_totals = df.groupby("Category", as_index=False)["Amount"].sum().sort_values("Amount", ascending=False)
    if not category_totals.empty:
        top_row = category_totals.iloc[0]
        share = (float(top_row["Amount"]) / max(float(category_totals["Amount"].sum()), 1.0)) * 100
        recs.append(
            f"AI detected spending concentration in {top_row['Category']} ({share:.1f}% of total). "
            "Set a category cap and monitor weekly drift."
        )

    anomaly_count = int(anomaly_df["IsAnomaly"].sum()) if "IsAnomaly" in anomaly_df else 0
    if anomaly_count > 0:
        recs.append(
            f"Anomaly model flagged {anomaly_count} unusual transactions. Review these entries for one-time leaks."
        )

    if predicted_spending is not None and income > 0:
        spend_ratio = predicted_spending / income
        if spend_ratio > 0.95:
            recs.append("AI forecast shows spending may exceed 95% of income next month; tighten discretionary spending.")
        elif spend_ratio < 0.70:
            recs.append("AI forecast indicates healthy margin next month; consider increasing SIP/emergency fund allocation.")

    if score < 60:
        recs.append("Behavior clustering places your current pattern in a risk segment; reduce high-variance categories.")
    elif score < 80:
        recs.append("You are in a moderate segment; stable savings automation can move you to a high-health segment.")
    else:
        recs.append("You are in a high-health financial segment; continue and optimize surplus into long-term assets.")

    return recs
