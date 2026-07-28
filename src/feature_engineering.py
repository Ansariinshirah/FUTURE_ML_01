"""
Step 2: Create time-based features (dates, lags, rolling averages).
"""
import pandas as pd


def add_features(df):
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["day_of_week"] = df["date"].dt.dayofweek
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)

    # Sort so lag/rolling features are calculated in correct time order
    df = df.sort_values(["store_nbr", "family", "date"])

    # Lag features: sales 7 and 14 days ago, per store + product family
    df["sales_lag_7"] = df.groupby(["store_nbr", "family"])["sales"].shift(7)
    df["sales_lag_14"] = df.groupby(["store_nbr", "family"])["sales"].shift(14)

    # Rolling 7-day average of past sales (shifted so it doesn't leak today's value)
    df["sales_roll_mean_7"] = (
        df.groupby(["store_nbr", "family"])["sales"]
        .transform(lambda s: s.shift(1).rolling(7).mean())
    )

    # Drop rows where lag/rolling features are NaN (earliest dates per group)
    df = df.dropna(subset=["sales_lag_7", "sales_lag_14", "sales_roll_mean_7"])

    return df


def run(df):
    print("Creating time-based features...")
    df = add_features(df)
    print(f"  Shape after feature engineering: {df.shape}")
    return df


if __name__ == "__main__":
    from src.data_preprocessing import run as load_and_clean
    df = load_and_clean()
    df = run(df)
    print(df.head())
