"""Generate actionable recommendations."""

from __future__ import annotations

import pandas as pd


def build_recommendations(
    df: pd.DataFrame,
    income: float,
    score: int,
    predicted_spending: float | None,
) -> list[str]:
    recs = []

    if income > 0:
        savings = float(df[df["Category"] == "Savings"]["Amount"].sum())
        savings_ratio = savings / income
        if savings_ratio < 0.20:
            recs.append("Increase savings to at least 20% of income for a stronger safety buffer.")

    category_totals = df.groupby("Category")["Amount"].sum().sort_values(ascending=False)
    if not category_totals.empty:
        top_cat = category_totals.index[0]
        top_amt = float(category_totals.iloc[0])
        recs.append(f"Review {top_cat} spending ({top_amt:.2f}) and trim avoidable costs.")

    if predicted_spending is not None and income > 0 and predicted_spending > income * 0.9:
        recs.append("Projected spending is high relative to income; set stricter weekly limits.")

    if score < 60:
        recs.append("Financial health score is below 60. Focus on reducing wants and automating savings.")
    elif score < 80:
        recs.append("Financial health is moderate. Small optimizations can move you to a strong range.")
    else:
        recs.append("Great discipline. Maintain habits and consider allocating extra funds to investments.")

    return recs
