"""
Step 1: Load raw CSVs, clean them, and merge store + holiday info.
Run directly to sanity-check this step on its own:
    python src/data_preprocessing.py
"""
import pandas as pd
from src import config


def load_raw_data():
    train = pd.read_csv(config.TRAIN_CSV, parse_dates=["date"])
    stores = pd.read_csv(config.STORES_CSV)
    holidays = pd.read_csv(config.HOLIDAYS_CSV, parse_dates=["date"])
    return train, stores, holidays


def clean_and_merge(train, stores, holidays):
    # Merge store metadata (city, state, type, cluster)
    df = train.merge(stores, on="store_nbr", how="left")

    # Flag holidays (drop transferred holidays, keep one row per date)
    holidays_simple = holidays[holidays["transferred"] == False][["date"]].drop_duplicates()
    holidays_simple["is_holiday"] = 1
    df = df.merge(holidays_simple, on="date", how="left")
    df["is_holiday"] = df["is_holiday"].fillna(0)

    # Remove negative sales (data errors)
    df = df[df["sales"] >= 0]

    return df


def run():
    print("Loading raw data...")
    train, stores, holidays = load_raw_data()
    print(f"  train.csv shape: {train.shape}")
    print(f"  Missing values in train:\n{train.isnull().sum()}")

    print("Cleaning and merging...")
    df = clean_and_merge(train, stores, holidays)
    print(f"  Merged/cleaned shape: {df.shape}")

    return df


if __name__ == "__main__":
    df = run()
    print(df.head())
