"""Financial health scoring logic."""

from __future__ import annotations

import pandas as pd

from .budgeting import classify_category


def financial_health_score(df: pd.DataFrame, income: float) -> dict:
    if income <= 0:
        raise ValueError("Monthly income must be greater than 0.")
    if df.empty:
        return {
            "score": 0,
            "details": {
                "savings_ratio_score": 0,
                "overspending_score": 0,
                "category_balance_score": 0,
            },
        }

    total_spend = float(df["Amount"].sum())
    savings = float(df[df["Category"] == "Savings"]["Amount"].sum())
    savings_ratio = savings / income

    # 0-40 points: ideal savings ratio >= 20%
    savings_ratio_score = min(40, (savings_ratio / 0.20) * 40)

    bucket_totals = {"Needs": 0.0, "Wants": 0.0, "Savings": 0.0}
    for _, row in df.iterrows():
        bucket_totals[classify_category(row["Category"])] += float(row["Amount"])

    wants_ratio = bucket_totals["Wants"] / income
    needs_ratio = bucket_totals["Needs"] / income

    # 0-30 points: penalties for overspending (wants > 30% and needs > 60% of income)
    overspend_penalty = 0
    if wants_ratio > 0.30:
        overspend_penalty += min(15, (wants_ratio - 0.30) * 100)
    if needs_ratio > 0.60:
        overspend_penalty += min(15, (needs_ratio - 0.60) * 100)
    overspending_score = max(0, 30 - overspend_penalty)

    # 0-30 points: balanced category distribution (lower concentration is healthier)
    category_distribution = df.groupby("Category")["Amount"].sum()
    concentration = float((category_distribution / total_spend).max())
    category_balance_score = max(0, 30 - ((concentration - 0.25) * 100))

    raw_score = savings_ratio_score + overspending_score + category_balance_score
    score = int(max(0, min(100, round(raw_score))))

    return {
        "score": score,
        "details": {
            "savings_ratio_score": round(savings_ratio_score, 2),
            "overspending_score": round(overspending_score, 2),
            "category_balance_score": round(category_balance_score, 2),
        },
    }
