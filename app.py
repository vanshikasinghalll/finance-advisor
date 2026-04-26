"""Personal AI Finance Advisor Streamlit app."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.analysis import category_percentages, compute_summary, monthly_category_breakdown
from src.budgeting import recommend_budget_50_30_20
from src.data_processing import preprocess_expenses
from src.prediction import train_and_predict_next_month
from src.recommendations import build_recommendations
from src.scoring import financial_health_score


st.set_page_config(page_title="Personal AI Finance Advisor", page_icon="💰", layout="wide")

st.title("💰 Personal AI Finance Advisor")
st.write("Track expenses, get budget guidance, score your financial health, and forecast next month spending.")


def manual_input_form() -> pd.DataFrame:
    st.subheader("Manual Expense Input")
    rows = st.number_input("Number of rows", min_value=1, max_value=50, value=5, step=1)
    manual_data = []
    for i in range(rows):
        c1, c2, c3 = st.columns(3)
        date = c1.date_input(f"Date {i+1}", key=f"date_{i}")
        category = c2.text_input(f"Category {i+1}", value="Food", key=f"cat_{i}")
        amount = c3.number_input(f"Amount {i+1}", min_value=0.0, value=1000.0, step=100.0, key=f"amt_{i}")
        manual_data.append({"Date": date, "Category": category, "Amount": amount})

    return pd.DataFrame(manual_data)


with st.sidebar:
    st.header("Input Options")
    income = st.number_input("Monthly Income", min_value=1.0, value=50000.0, step=1000.0)
    data_source = st.radio("Choose data source", ["Upload CSV", "Manual Input"])
    st.caption("CSV columns required: Date, Category, Amount")


raw_df = None
if data_source == "Upload CSV":
    uploaded_file = st.file_uploader("Upload expense CSV", type=["csv"])
    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
    else:
        st.info("Upload a file or switch to manual input.")
else:
    raw_df = manual_input_form()

if raw_df is None:
    st.stop()

try:
    df = preprocess_expenses(raw_df)
except ValueError as err:
    st.error(str(err))
    st.stop()

if df.empty:
    st.warning("No valid rows found after preprocessing.")
    st.stop()

summary = compute_summary(df)
category_df = category_percentages(summary["category_spending"])
monthly_breakdown = monthly_category_breakdown(df)
budget_data = recommend_budget_50_30_20(df, income)
score_data = financial_health_score(df, income)
forecast = train_and_predict_next_month(df)
recs = build_recommendations(df, income, score_data["score"], forecast["prediction"])

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Spending", f"₹{summary['total_spending']:.2f}")
c2.metric("Average Transaction", f"₹{summary['avg_transaction']:.2f}")
c3.metric("Top Category", summary["top_category"])
c4.metric("Financial Health Score", f"{score_data['score']}/100")

st.subheader("Expense Overview")
col_left, col_right = st.columns(2)

with col_left:
    pie = px.pie(category_df, names="Category", values="Amount", title="Category-wise Spending")
    st.plotly_chart(pie, use_container_width=True)

with col_right:
    bar = px.bar(category_df, x="Category", y="Amount", title="Category Spending", text_auto=".2s")
    st.plotly_chart(bar, use_container_width=True)

st.subheader("Monthly Category Trend")
trend = px.bar(
    monthly_breakdown,
    x="Month",
    y="Amount",
    color="Category",
    barmode="stack",
    title="Monthly Spending by Category",
)
st.plotly_chart(trend, use_container_width=True)

st.subheader("Budget Recommendation (50/30/20 Rule)")
st.dataframe(budget_data["comparison_df"], use_container_width=True)

st.subheader("Expense Forecast")
if forecast["prediction"] is None:
    st.info(forecast["message"])
else:
    st.success(
        f"Predicted spending for {forecast['next_month'].strftime('%B %Y')}: "
        f"₹{forecast['prediction']:.2f}"
    )
    forecast_df = forecast["monthly_df"].copy()
    line = px.line(forecast_df, x="Month", y="MonthlyTotal", markers=True, title="Monthly Total Spending")
    st.plotly_chart(line, use_container_width=True)

st.subheader("Recommendations")
for item in recs:
    st.write(f"- {item}")

with st.expander("Preview Processed Data"):
    st.dataframe(df, use_container_width=True)
