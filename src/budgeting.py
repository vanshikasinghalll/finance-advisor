"""Budget recommendation logic."""

from __future__ import annotations

import pandas as pd


NEEDS = {"Rent", "Utilities", "Food", "Healthcare", "Transport"}
WANTS = {"Entertainment", "Shopping", "Travel", "Subscriptions"}


def classify_category(category: str) -> str:
    if category in NEEDS:
        return "Needs"
    if category in WANTS:
        return "Wants"
    if category == "Savings":
        return "Savings"
    return "Needs"


def recommend_budget_50_30_20(df: pd.DataFrame, income: float) -> dict:
    if income <= 0:
        raise ValueError("Monthly income must be greater than 0.")

    current = {"Needs": 0.0, "Wants": 0.0, "Savings": 0.0}
    for _, row in df.iterrows():
        bucket = classify_category(row["Category"])
        current[bucket] += float(row["Amount"])

    recommended = {
        "Needs": income * 0.50,
        "Wants": income * 0.30,
        "Savings": income * 0.20,
    }

    comparison = []
    for bucket in ["Needs", "Wants", "Savings"]:
        diff = current[bucket] - recommended[bucket]
        status = (
            "Above recommendation"
            if diff > 0
            else "Below recommendation"
            if diff < 0
            else "On target"
        )
        comparison.append(
            {
                "Bucket": bucket,
                "Current": round(current[bucket], 2),
                "Recommended": round(recommended[bucket], 2),
                "Difference": round(diff, 2),
                "Status": status,
            }
        )

    return {
        "current": current,
        "recommended": recommended,
        "comparison_df": pd.DataFrame(comparison),
    }
