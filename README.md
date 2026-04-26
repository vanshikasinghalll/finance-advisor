# Personal AI Finance Advisor

An end-to-end Python project that analyzes expenses, recommends budgets, scores financial health, predicts next month spending, and presents results in an interactive Streamlit dashboard.

## Features

- Expense data ingestion from CSV or manual entry
- Data cleaning and category-wise analysis
- 50/30/20 budget recommendation engine
- Financial health score (0-100) based on savings and spending behavior
- Monthly expense forecasting using linear regression
- Actionable recommendation generator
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

## Resume-Friendly Description

Built a Personal AI Finance Advisor that processes user expense data, performs category-level financial analysis, generates budget recommendations using rule-based logic, forecasts monthly spending using machine learning, and visualizes insights in an interactive Streamlit dashboard.
