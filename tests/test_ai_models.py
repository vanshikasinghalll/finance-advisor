import pandas as pd

from src.ai_models import ai_financial_score, ai_forecast, ai_recommendations, detect_spending_anomalies


def _sample_df() -> pd.DataFrame:
    data = [
        {"Date": "2026-01-01", "Category": "Rent", "Amount": 12000},
        {"Date": "2026-01-05", "Category": "Food", "Amount": 3800},
        {"Date": "2026-01-10", "Category": "Shopping", "Amount": 2100},
        {"Date": "2026-01-15", "Category": "Savings", "Amount": 6000},
        {"Date": "2026-02-01", "Category": "Rent", "Amount": 12000},
        {"Date": "2026-02-07", "Category": "Food", "Amount": 4100},
        {"Date": "2026-02-12", "Category": "Transport", "Amount": 1800},
        {"Date": "2026-02-15", "Category": "Savings", "Amount": 6500},
        {"Date": "2026-03-01", "Category": "Rent", "Amount": 12000},
        {"Date": "2026-03-08", "Category": "Food", "Amount": 4300},
        {"Date": "2026-03-11", "Category": "Entertainment", "Amount": 1700},
        {"Date": "2026-03-15", "Category": "Savings", "Amount": 7000},
    ]
    df = pd.DataFrame(data)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def test_ai_forecast_returns_prediction():
    result = ai_forecast(_sample_df())
    assert result["prediction"] is not None
    assert result["prediction"] >= 0


def test_anomaly_detection_returns_expected_columns():
    result = detect_spending_anomalies(_sample_df())
    assert "IsAnomaly" in result.columns
    assert "AnomalyScore" in result.columns


def test_ai_financial_score_range():
    result = ai_financial_score(_sample_df(), income=50000)
    assert 0 <= result["score"] <= 100
    assert result["label"] in {"Strong", "Moderate", "At Risk", "Stable"}


def test_ai_recommendations_not_empty():
    df = _sample_df()
    anomalies = detect_spending_anomalies(df)
    recs = ai_recommendations(df, income=50000, score=70, predicted_spending=35000, anomaly_df=anomalies)
    assert isinstance(recs, list)
    assert len(recs) > 0
