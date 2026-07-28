"""
Main entry point. Run this one file to execute the entire project pipeline:
data loading -> cleaning -> feature engineering -> EDA -> model training -> visualization.

Run from the project root folder:
    python main.py
"""
from src import data_preprocessing
from src import feature_engineering
from src import eda
from src import train_model
from src import visualize_forecast


def main():
    print("=" * 60)
    print("STEP 1: Load & Clean Data")
    print("=" * 60)
    df = data_preprocessing.run()

    print("\n" + "=" * 60)
    print("STEP 2: Feature Engineering")
    print("=" * 60)
    df = feature_engineering.run(df)

    print("\n" + "=" * 60)
    print("STEP 3: Exploratory Data Analysis")
    print("=" * 60)
    eda.run(df)

    print("\n" + "=" * 60)
    print("STEP 4: Train Models")
    print("=" * 60)
    results = train_model.run(df)

    print("\n" + "=" * 60)
    print("STEP 5: Business-Friendly Visualizations")
    print("=" * 60)
    visualize_forecast.run(results)

    print("\n" + "=" * 60)
    print("DONE. Check outputs/figures/ for charts and outputs/models/ for the saved model.")
    print("=" * 60)


if __name__ == "__main__":
    main()
