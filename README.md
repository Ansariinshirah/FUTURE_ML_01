# Sales & Demand Forecasting System

Internship project — Future Interns, Machine Learning Task 1 (2026)

## Overview
Predicts future sales/demand from historical retail data and presents results in a
business-friendly way for store owners, startup founders, or business managers.
Built as plain Python scripts (no Jupyter) to keep the environment lightweight.

## Dataset
[Store Sales - Time Series Forecasting (Kaggle / Corporación Favorita)](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)

Place these files in `data/raw/` before running:
- `train.csv`
- `stores.csv`
- `holidays_events.csv`

## Project Structure
```
sales-demand-forecasting/
├── data/
│   ├── raw/              # original downloaded CSVs
│   └── processed/        # optional saved cleaned data
├── src/
│   ├── config.py             # shared file paths/settings
│   ├── data_preprocessing.py # Step 1: load, clean, merge
│   ├── feature_engineering.py# Step 2: time-based features
│   ├── eda.py                 # Step 3: exploratory charts
│   ├── train_model.py         # Step 4: train + evaluate models
│   └── visualize_forecast.py  # Step 5: business-friendly charts
├── outputs/
│   ├── figures/           # saved chart PNGs
│   └── models/            # saved trained model (.pkl)
├── main.py                # runs the entire pipeline
├── requirements.txt
└── README.md
```

## Setup
```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
pip install -r requirements.txt
```

## Run
```bash
python main.py
```
Charts appear in `outputs/figures/`, the trained model in `outputs/models/`.

## Approach
1. Data cleaning and missing-value handling
2. Time-based feature engineering (date parts, lags, rolling averages, holiday flags)
3. Exploratory analysis of trends and seasonality
4. Forecasting with Linear Regression (baseline) and Random Forest (main model)
5. Time-based train/test split (not random shuffle) with MAE, RMSE, R² evaluation
6. Business-friendly visualizations of actual vs. predicted sales
7. Saved trained model for reuse

## Interactive Dashboard (app.py) — "SmartForecast Studio"
This isn't just a notebook demo — it's built to work the way a real product
would, usable by any store owner or business, not just on the sample dataset:

- **Bring your own data** — upload any CSV (Shopify, Square, Excel, any POS
  export). Map your own date/sales/store/promotion columns through the UI —
  no need to match a specific schema.
- **Confidence-band forecasting** — uncertainty bands come from the actual
  spread of predictions across every tree in the Random Forest, not a fixed
  +/- margin.
- **What-If Promotion Simulator** — a slider lets you simulate increasing or
  decreasing promotional activity and see the model's forecast shift live.
- **Automatic anomaly detection** — flags specific days where actual sales
  deviated sharply (>2 standard deviations) from what the model expected.
- **Store/category performance ranking** — ranks each store or category as
  over- or under-performing relative to its own forecast.
- **Auto-generated business narrative** — a plain-English paragraph
  summarizing trend direction, model reliability, standout performers, and
  any detected anomalies.
- **Downloadable reports** — export the forecast data as CSV and a
  ready-to-share executive summary as a text report.

Run it with:
```bash
streamlit run app.py
```
Two modes are available on launch: **Try Live Demo** (uses the Kaggle sample
dataset already in this repo) or **Upload My Own Sales Data** (works with
any business's sales history).

## Business Use Case
Helps a retail manager decide how much stock to order for the next 1-4 weeks, plan
staffing around demand spikes, and avoid overstocking.
