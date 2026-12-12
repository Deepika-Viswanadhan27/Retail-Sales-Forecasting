"""Streamlit dashboard. Run train.py first."""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

OUT = Path("outputs")
st.set_page_config(page_title="Retail Forecast", layout="wide")
st.title("Retail Sales Forecasting and Stock Alerts")

if not (OUT / "forecast.csv").exists():
    st.error("No results found. Run `python train.py` first.")
    st.stop()

sales, alerts, customers, models = st.tabs(["Sales", "Stock alerts", "Customers", "Model results"])

with sales:
    monthly = pd.read_csv(OUT / "monthly_revenue.csv")
    st.plotly_chart(px.line(monthly, x="Month", y="Revenue", title="Monthly revenue"))
    top = pd.read_csv(OUT / "top_products.csv")
    st.plotly_chart(px.bar(top, x="Revenue", y="Description", orientation="h", title="Top 10 products"))

with alerts:
    data = pd.read_csv(OUT / "forecast.csv", dtype={"StockCode": str})
    st.write(f"Forecast for {data['Month'].iloc[0]}. Enter your current stock below.")
    data["Current stock"] = 0
    buffer = st.slider("Safety stock (%)", 0, 50, 20)
    edited = st.data_editor(
        data[["StockCode", "Product", "forecast", "Current stock"]],
        disabled=["StockCode", "Product", "forecast"],
        hide_index=True,
    )
    needed = (edited["forecast"] * (1 + buffer / 100)).round()
    edited["Order quantity"] = (needed - edited["Current stock"].fillna(0)).clip(lower=0).astype(int)
    restock = edited[edited["Order quantity"] > 0].sort_values("Order quantity", ascending=False)
    st.subheader(f"{len(restock)} products to restock")
    st.dataframe(restock, hide_index=True)
    st.download_button("Download restock list", restock.to_csv(index=False), "restock.csv")

with customers:
    rfm = pd.read_csv(OUT / "customers.csv")
    st.plotly_chart(px.scatter(rfm, x="Recency", y="Monetary", color=rfm["Cluster"].astype(str), log_y=True))
    st.write("Average values per group")
    st.dataframe(rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean().round(1))

with models:
    st.write("Mean absolute error in units on the last 3 months. Lower is better.")
    st.dataframe(pd.read_csv(OUT / "model_results.csv"), hide_index=True)