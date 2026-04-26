# Personal AI Finance Advisor

An end-to-end AI-powered Python project that analyzes expenses, detects anomalies, clusters user behavior, forecasts next month spending, and presents insights in an interactive Streamlit dashboard.

## Live Demo

- Deployed App: https://displaying-demanding-content-exam.trycloudflare.com

## Features

- Expense data ingestion from CSV or manual entry
- Data cleaning and category-wise analysis
- AI ensemble forecasting (Linear Regression + Random Forest)
- AI anomaly detection for unusual transactions (Isolation Forest)
- AI behavioral segmentation and financial score (KMeans clustering)
- AI-generated recommendations based on model outputs
- Interactive dashboard with Plotly charts

## Tech Stack

- Python
- pandas
- Plotly
- scikit-learn
- Streamlit

## Project Structure

```text
.
|-- app.py
|-- requirements.txt
|-- data/
|   `-- sample_expenses.csv
`-- src/
    |-- __init__.py
    |-- analysis.py
    |-- budgeting.py
    |-- data_processing.py
    |-- prediction.py
    |-- recommendations.py
    `-- scoring.py
```

## Setup

1. Create and activate virtual environment:

   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the dashboard:

   ```bash
   streamlit run app.py
   ```

4. In the app:
   - Upload `data/sample_expenses.csv` or use manual entry.
   - Enter your monthly income.
   - Review analysis, score, prediction, and recommendations.

## AI Capabilities

- Ensemble time-series spending forecast (Linear Regression + Random Forest)
- Transaction anomaly detection (Isolation Forest)
- Behavior-based financial scoring segment (KMeans clustering)
- AI recommendations generated from model outputs and forecast risk

## Deployment Ready

This repository is production-ready with:

- `Procfile` for platform deployment compatibility
- `.streamlit/config.toml` for stable runtime settings
- `runtime.txt` for pinned Python runtime
- GitHub Actions CI workflow at `.github/workflows/ci.yml`
- AI tests in `tests/test_ai_models.py`

## Quick Deploy Options

- Streamlit Community Cloud:
  - Import this GitHub repo
  - Set main file as `app.py`
- Render/Railway/Heroku-like platforms:
  - Build command: `pip install -r requirements.txt`
  - Start command: `streamlit run app.py --server.port=$PORT --server.address=0.0.0.0`

## Resume-Friendly Description

Built a Personal AI Finance Advisor that processes user expense data, performs model-driven analysis, detects anomalies with Isolation Forest, predicts monthly spending using an ensemble ML model, and generates AI recommendations through behavior clustering in an interactive Streamlit dashboard.
