"""
Generic forecasting pipeline — works on ANY sales dataset, not just the
Kaggle Favorita schema. This is what makes the product usable by a real
store owner: they upload their own export (from Shopify, Square, Excel,
whatever), map their columns once, and get the same forecasting engine.

Standard internal schema after loading, regardless of source:
    date          (datetime)
    sales         (float)
    store_id      (str/int) - defaults to a single dummy group if not provided
    onpromotion   (float)   - defaults to 0 if not provided
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


def to_standard_schema(df, date_col, target_col, group_col=None, promo_col=None):
    """Rename/select arbitrary user columns into the standard internal schema."""
    out = pd.DataFrame()
    out["date"] = pd.to_datetime(df[date_col], errors="coerce")
    out["sales"] = pd.to_numeric(df[target_col], errors="coerce")
    out["store_id"] = df[group_col].astype(str) if group_col else "all"
    out["onpromotion"] = pd.to_numeric(df[promo_col], errors="coerce").fillna(0) if promo_col else 0

    out = out.dropna(subset=["date", "sales"])
    out = out[out["sales"] >= 0]
    return out


def engineer_features(df):
    """Same lag/rolling/seasonality logic as the core pipeline, generalized
    to work on any 'store_id' grouping (even a single dummy group)."""
    df = df.copy()
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["day_of_week"] = df["date"].dt.dayofweek
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)

    df = df.sort_values(["store_id", "date"])

    df["sales_lag_7"] = df.groupby("store_id")["sales"].shift(7)
    df["sales_lag_14"] = df.groupby("store_id")["sales"].shift(14)
    df["sales_roll_mean_7"] = (
        df.groupby("store_id")["sales"].transform(lambda s: s.shift(1).rolling(7).mean())
    )

    df = df.dropna(subset=["sales_lag_7", "sales_lag_14", "sales_roll_mean_7"])
    return df


FEATURES = [
    "onpromotion", "year", "month", "day", "day_of_week",
    "is_weekend", "week_of_year", "sales_lag_7", "sales_lag_14", "sales_roll_mean_7",
]


def time_based_split(df, features=FEATURES, target="sales", train_frac=0.85):
    model_df = df[features + [target, "date", "store_id"]].dropna()
    cutoff_date = model_df["date"].quantile(train_frac)
    train_data = model_df[model_df["date"] <= cutoff_date]
    test_data = model_df[model_df["date"] > cutoff_date]

    if len(train_data) < 20 or len(test_data) < 5:
        raise ValueError(
            "Not enough historical data for a reliable forecast. "
            "Please provide at least a few months of daily sales history."
        )

    X_train, y_train = train_data[features], train_data[target]
    X_test, y_test = test_data[features], test_data[target]
    return X_train, X_test, y_train, y_test, test_data, cutoff_date


def train_random_forest(X_train, y_train, n_estimators=100, max_depth=15):
    model = RandomForestRegressor(
        n_estimators=n_estimators, max_depth=max_depth, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model


def predict_with_confidence(model, X, lower_q=0.05, upper_q=0.95):
    """Uncertainty band from the spread of predictions across every tree
    in the forest — a genuine confidence interval, not a flat +/- margin."""
    tree_preds = np.stack([tree.predict(X) for tree in model.estimators_], axis=0)
    mean_pred = tree_preds.mean(axis=0)
    lower = np.quantile(tree_preds, lower_q, axis=0)
    upper = np.quantile(tree_preds, upper_q, axis=0)
    return mean_pred, lower, upper


def run_full_pipeline(df, date_col, target_col, group_col=None, promo_col=None):
    """One call: raw uploaded dataframe -> trained model + evaluated test set."""
    std_df = to_standard_schema(df, date_col, target_col, group_col, promo_col)
    feat_df = engineer_features(std_df)

    X_train, X_test, y_train, y_test, test_data, cutoff_date = time_based_split(feat_df)
    model = train_random_forest(X_train, y_train)

    preds, lower, upper = predict_with_confidence(model, X_test)
    test_data = test_data.copy()
    test_data["predicted_sales"] = preds
    test_data["lower_bound"] = lower
    test_data["upper_bound"] = upper
    test_data["residual"] = test_data["sales"] - test_data["predicted_sales"]

    has_groups = std_df["store_id"].nunique() > 1
    has_promo = (std_df["onpromotion"] != 0).any()

    return {
        "model": model,
        "test_data": test_data,
        "X_test": X_test,
        "has_groups": has_groups,
        "has_promo": has_promo,
        "cutoff_date": cutoff_date,
    }
