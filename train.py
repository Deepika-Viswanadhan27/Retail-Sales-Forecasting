"""Clean the data, forecast monthly product demand and segment customers."""
import sys
from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None

FEATURES = ["lag1", "lag2", "lag3", "avg3", "month"]
OUT = Path("outputs")


def load(path):
    if path.endswith(".xlsx"):
        df = pd.concat(pd.read_excel(path, sheet_name=None).values(), ignore_index=True)
    else:
        df = pd.read_csv(path, encoding="latin1")
    df = df.drop_duplicates()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["StockCode"] = df["StockCode"].astype(str)
    # Drop cancellations, returns, bad prices and non-product rows (postage, fees)
    df = df[~df["Invoice"].astype(str).str.startswith("C")]
    df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]
    df = df[df["StockCode"].str.match(r"^\d{5}")].copy()
    df["Revenue"] = df["Quantity"] * df["Price"]
    df["Month"] = df["InvoiceDate"].dt.to_period("M")
    return df


def monthly_demand(df, top_n=200, min_history=12):
    # An unfinished final month would look like a fall in demand
    last = df["InvoiceDate"].max()
    if not last.is_month_end:
        df = df[df["Month"] < last.to_period("M")]
    months = pd.period_range(df["Month"].min(), df["Month"].max(), freq="M")
    if len(months) < min_history:
        sys.exit(f"Need at least {min_history} full months of data.")
    # Choose products using only the months before the test period
    past = df[df["Month"] < months[-3]]
    top = past.groupby("StockCode")["Quantity"].sum().nlargest(top_n).index
    table = (df[df["StockCode"].isin(top)]
             .pivot_table(index="Month", columns="StockCode", values="Quantity", aggfunc="sum")
             .reindex(months)
             .fillna(0))
    return table


def make_features(table):
    frames = []
    # One extra empty row for the month we want to predict
    future = table.reindex(table.index.append(pd.PeriodIndex([table.index[-1] + 1])))
    for code in future.columns:
        s = future[code]
        frames.append(pd.DataFrame({
            "StockCode": code,
            "Month": future.index,
            "lag1": s.shift(1).values,
            "lag2": s.shift(2).values,
            "lag3": s.shift(3).values,
            "avg3": s.shift(1).rolling(3).mean().values,
            "month": future.index.month,
            "demand": s.values,
        }))
    return pd.concat(frames, ignore_index=True).dropna(subset=FEATURES)


def forecast(table):
    data = make_features(table)
    next_month = table.index[-1] + 1
    known = data[data["Month"] < next_month]
    test_start = table.index[-3]
    train, test = known[known["Month"] < test_start], known[known["Month"] >= test_start]

    models = {"Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=42)}
    if XGBRegressor:
        models["XGBoost"] = XGBRegressor(n_estimators=300, learning_rate=0.03, max_depth=4, random_state=42)

    scores = {"Baseline (3-month average)": mean_absolute_error(test["demand"], test["avg3"])}
    for name, model in models.items():
        model.fit(train[FEATURES], train["demand"])
        scores[name] = mean_absolute_error(test["demand"], model.predict(test[FEATURES]))

    best = min(scores, key=scores.get)
    future = data[data["Month"] == next_month].copy()
    if best in models:
        models[best].fit(known[FEATURES], known["demand"])
        future["forecast"] = models[best].predict(future[FEATURES])
    else:
        future["forecast"] = future["avg3"]
    future["forecast"] = future["forecast"].clip(lower=0).round().astype(int)

    results = pd.DataFrame({"model": list(scores), "MAE": list(scores.values())})
    return results, future[["StockCode", "Month", "forecast"]]


def segment_customers(df, k=4):
    d = df.dropna(subset=["Customer ID"])
    today = d["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = d.groupby("Customer ID").agg(
        Recency=("InvoiceDate", lambda x: (today - x.max()).days),
        Frequency=("Invoice", "nunique"),
        Monetary=("Revenue", "sum"),
    )
    # Log scale stops a few very large buyers from dominating the clusters
    scaled = StandardScaler().fit_transform(rfm.apply(lambda c: c.clip(lower=1)).pipe(lambda x: x.map(__import__("math").log)))
    rfm["Cluster"] = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(scaled)
    return rfm


def main(path):
    OUT.mkdir(exist_ok=True)
    df = load(path)
    results, future = forecast(monthly_demand(df))
    names = df.dropna(subset=["Description"]).groupby("StockCode")["Description"].first()
    future.insert(1, "Product", future["StockCode"].map(names))

    monthly = df.groupby("Month")["Revenue"].sum().reset_index()
    monthly.to_csv(OUT / "monthly_revenue.csv", index=False)
    df.groupby("Description")["Revenue"].sum().nlargest(10).to_csv(OUT / "top_products.csv")
    results.to_csv(OUT / "model_results.csv", index=False)
    future.to_csv(OUT / "forecast.csv", index=False)
    segment_customers(df).to_csv(OUT / "customers.csv")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/online_retail_II.xlsx")