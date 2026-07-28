"""
Step 4: Time-based train/test split, then train Linear Regression (baseline)
and Random Forest (main model).
"""
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
from src import config


def time_based_split(df):
    model_df = df[config.FEATURES + [config.TARGET, "date"]].dropna()

    # Train on the earliest 85% of dates, test on the most recent 15%
    cutoff_date = model_df["date"].quantile(0.85)
    train_data = model_df[model_df["date"] <= cutoff_date]
    test_data = model_df[model_df["date"] > cutoff_date]

    X_train, y_train = train_data[config.FEATURES], train_data[config.TARGET]
    X_test, y_test = test_data[config.FEATURES], test_data[config.TARGET]

    print(f"  Train size: {X_train.shape}, Test size: {X_test.shape}")
    print(f"  Train up to: {cutoff_date}")

    return X_train, X_test, y_train, y_test, test_data


def evaluate(y_true, y_pred, name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"  {name} -> MAE: {mae:.2f}, RMSE: {rmse:.2f}, R2: {r2:.3f}")
    return mae, rmse, r2


def run(df):
    print("Splitting data (time-based)...")
    X_train, X_test, y_train, y_test, test_data = time_based_split(df)

    print("Training Linear Regression (baseline)...")
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    lr_preds = lr_model.predict(X_test)
    lr_scores = evaluate(y_test, lr_preds, "Linear Regression")

    print("Training Random Forest (main model)...")
    rf_model = RandomForestRegressor(n_estimators=150, max_depth=15, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    rf_preds = rf_model.predict(X_test)
    rf_scores = evaluate(y_test, rf_preds, "Random Forest")

    # Save the trained Random Forest model
    joblib.dump(rf_model, config.MODEL_PATH)
    print(f"  Model saved to: {config.MODEL_PATH}")

    return {
        "rf_model": rf_model,
        "test_data": test_data,
        "rf_preds": rf_preds,
        "lr_scores": lr_scores,
        "rf_scores": rf_scores,
    }


if __name__ == "__main__":
    from src.data_preprocessing import run as load_and_clean
    from src.feature_engineering import run as add_features
    df = load_and_clean()
    df = add_features(df)
    run(df)
