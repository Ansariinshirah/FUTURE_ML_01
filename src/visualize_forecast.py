"""
Step 5: Business-friendly visualizations — actual vs predicted sales,
model comparison chart, and feature importance.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os
from src import config

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 5)


def plot_actual_vs_predicted(test_data, rf_preds):
    test_data = test_data.copy()
    test_data["predicted_sales"] = rf_preds

    daily_compare = test_data.groupby("date").agg(
        actual_sales=("sales", "sum"),
        predicted_sales=("predicted_sales", "sum"),
    ).reset_index()

    plt.figure()
    plt.plot(daily_compare["date"], daily_compare["actual_sales"],
             label="Actual Sales", color="#2E86AB", linewidth=2)
    plt.plot(daily_compare["date"], daily_compare["predicted_sales"],
             label="Predicted Sales", color="#F26419", linestyle="--", linewidth=2)
    plt.title("Actual vs Predicted Sales (Random Forest Forecast)")
    plt.xlabel("Date")
    plt.ylabel("Total Sales")
    plt.legend()
    plt.tight_layout()
    path = os.path.join(config.FIGURES_DIR, "actual_vs_predicted.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_model_comparison(lr_scores, rf_scores):
    results = pd.DataFrame({
        "Model": ["Linear Regression", "Random Forest"],
        "MAE": [lr_scores[0], rf_scores[0]],
        "RMSE": [lr_scores[1], rf_scores[1]],
    })
    plt.figure()
    sns.barplot(data=results.melt(id_vars="Model", value_vars=["MAE", "RMSE"]),
                x="Model", y="value", hue="variable")
    plt.title("Model Error Comparison (Lower is Better)")
    plt.ylabel("Error")
    plt.tight_layout()
    path = os.path.join(config.FIGURES_DIR, "model_comparison.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def plot_feature_importance(rf_model):
    importance = pd.Series(rf_model.feature_importances_, index=config.FEATURES).sort_values(ascending=False)
    plt.figure()
    sns.barplot(x=importance.values, y=importance.index, color="#2E86AB")
    plt.title("What Drives Sales Predictions Most? (Feature Importance)")
    plt.xlabel("Importance")
    plt.tight_layout()
    path = os.path.join(config.FIGURES_DIR, "feature_importance.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")


def run(results):
    print("Generating business-friendly forecast visualizations...")
    plot_actual_vs_predicted(results["test_data"], results["rf_preds"])
    plot_model_comparison(results["lr_scores"], results["rf_scores"])
    plot_feature_importance(results["rf_model"])
