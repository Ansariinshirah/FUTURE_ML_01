"""
Step 3: Exploratory Data Analysis — saves charts as PNG files
(no notebook needed, just open the PNGs in outputs/figures/).
"""
import matplotlib
matplotlib.use("Agg")  # saves files without needing a display window
import matplotlib.pyplot as plt
import seaborn as sns
import os
from src import config

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 5)


def plot_daily_sales_trend(df):
    daily_sales = df.groupby("date")["sales"].sum().reset_index()
    plt.figure()
    plt.plot(daily_sales["date"], daily_sales["sales"], color="#2E86AB")
    plt.title("Total Daily Sales Over Time")
    plt.xlabel("Date")
    plt.ylabel("Total Sales")
    plt.tight_layout()
    path = os.path.join(config.FIGURES_DIR, "daily_sales_trend.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_monthly_seasonality(df):
    monthly_sales = df.groupby("month")["sales"].mean().reset_index()
    plt.figure()
    sns.barplot(data=monthly_sales, x="month", y="sales", color="#2E86AB")
    plt.title("Average Sales by Month (Seasonality Check)")
    plt.xlabel("Month")
    plt.ylabel("Average Sales")
    plt.tight_layout()
    path = os.path.join(config.FIGURES_DIR, "monthly_seasonality.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def run(df):
    print("Generating EDA charts...")
    plot_daily_sales_trend(df)
    plot_monthly_seasonality(df)


if __name__ == "__main__":
    from src.data_preprocessing import run as load_and_clean
    from src.feature_engineering import run as add_features
    df = load_and_clean()
    df = add_features(df)
    run(df)
