"""
Central config: file paths and shared settings used by every script.
Keeping this in one place means you only update a path once if it changes.
"""
import os

# Project root = one level up from src/
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DATA_DIR = os.path.join(ROOT_DIR, "data", "raw")
PROCESSED_DATA_DIR = os.path.join(ROOT_DIR, "data", "processed")
FIGURES_DIR = os.path.join(ROOT_DIR, "outputs", "figures")
MODELS_DIR = os.path.join(ROOT_DIR, "outputs", "models")

TRAIN_CSV = os.path.join(RAW_DATA_DIR, "train.csv")
STORES_CSV = os.path.join(RAW_DATA_DIR, "stores.csv")
HOLIDAYS_CSV = os.path.join(RAW_DATA_DIR, "holidays_events.csv")

PROCESSED_CSV = os.path.join(PROCESSED_DATA_DIR, "featured_sales.csv")
MODEL_PATH = os.path.join(MODELS_DIR, "random_forest_sales_model.pkl")

FEATURES = [
    "store_nbr", "onpromotion", "is_holiday", "year", "month", "day",
    "day_of_week", "is_weekend", "week_of_year",
    "sales_lag_7", "sales_lag_14", "sales_roll_mean_7",
]
TARGET = "sales"
