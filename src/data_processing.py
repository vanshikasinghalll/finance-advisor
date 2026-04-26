"""Data loading and preprocessing utilities."""

from __future__ import annotations

import pandas as pd

REQUIRED_COLUMNS = ["Date", "Category", "Amount"]


def validate_columns(df: pd.DataFrame) -> None:
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def preprocess_expenses(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and normalize the input expenses data.
    """
    validate_columns(df)
    processed = df.copy()

    processed["Date"] = pd.to_datetime(processed["Date"], errors="coerce")
    processed["Category"] = processed["Category"].astype(str).str.strip().str.title()
    processed["Amount"] = pd.to_numeric(processed["Amount"], errors="coerce")

    processed = processed.dropna(subset=["Date", "Category", "Amount"])
    processed = processed[processed["Amount"] >= 0]
    processed = processed.sort_values("Date").reset_index(drop=True)

    return processed


def to_monthly_totals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate overall spending totals by month.
    """
    monthly = df.copy()
    monthly["Month"] = monthly["Date"].dt.to_period("M").dt.to_timestamp()
    totals = monthly.groupby("Month", as_index=False)["Amount"].sum()
    totals = totals.rename(columns={"Amount": "MonthlyTotal"})
    return totals
