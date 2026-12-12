# Retail Sales Forecasting and Stock Alert System

Predicts next month's product demand from shop transactions and lists what to restock.

## Features
- Data cleaning and sales analysis
- Demand forecasting: 3-month average baseline, Random Forest, XGBoost
- Customer segmentation with RFM and K-Means
- Streamlit dashboard with restock alerts

## Dataset
[Online Retail II, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/502/online+retail+ii).
Download it and place `online_retail_II.xlsx` in a `data/` folder.

## Run
```bash
pip install -r requirements.txt
python train.py
streamlit run app.py
```

## Results
Run `train.py`, then copy the values from `outputs/model_results.csv` here.

| Model | MAE (units) |
|---|---|
| Baseline (3-month average) | |
| Random Forest | |
| XGBoost | |

## Screenshots
Add dashboard screenshots here.

## Limitations
- Only about two years of data, so yearly seasonality is hard to learn
- Forecasts cover the 200 best-selling products
- Past sales can understate demand when an item was out of stock

## Author
Papitha V, BCA