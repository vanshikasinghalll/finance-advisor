"""Expense analysis functions."""

from __future__ import annotations

import pandas as pd


def compute_summary(df: pd.DataFrame) -> dict:
    total_spending = float(df["Amount"].sum())
    avg_transaction = float(df["Amount"].mean()) if not df.empty else 0.0

    category_spending = (
        df.groupby("Category", as_index=False)["Amount"].sum().sort_values("Amount", ascending=False)
    )

    top_category = category_spending.iloc[0]["Category"] if not category_spending.empty else "N/A"

    return {
        "total_spending": total_spending,
        "avg_transaction": avg_transaction,
        "top_category": top_category,
        "category_spending": category_spending,
    }


def category_percentages(category_spending: pd.DataFrame) -> pd.DataFrame:
    if category_spending.empty:
        return category_spending.assign(Percentage=[])

    total = category_spending["Amount"].sum()
    data = category_spending.copy()
    data["Percentage"] = (data["Amount"] / total) * 100
    return data


def monthly_category_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["Month"] = data["Date"].dt.to_period("M").dt.to_timestamp()
    out = data.groupby(["Month", "Category"], as_index=False)["Amount"].sum()
    return out
