from pathlib import Path
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

INPUT_PATH = Path("data/ingested/car_price.csv")
TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")
TARGET = "msrp"

NUMERIC_IMPUTE_COLS = ["engine_hp", "engine_cylinders", "number_of_doors"]


def main():
    with open("params.yaml", "r", encoding="utf-8") as file:
        params = yaml.safe_load(file)

    data = pd.read_csv(INPUT_PATH)

    # Remove exact duplicate records and rows with missing target before splitting.
    before = len(data)
    data = data.drop_duplicates().dropna(subset=[TARGET]).reset_index(drop=True)
    print(f"Removed {before - len(data)} duplicate or missing-target rows.")

    if TARGET not in data.columns:
        raise ValueError(f"Target column '{TARGET}' is missing.")

    X = data.drop(columns=[TARGET])
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=float(params["test_size"]),
        random_state=int(params["random_state"]),
    )

    X_train = X_train.copy()
    X_test = X_test.copy()

    # Fit imputation statistics on training data only to avoid data leakage.
    for col in NUMERIC_IMPUTE_COLS:
        median_val = X_train[col].median()
        X_train[col] = X_train[col].fillna(median_val)
        X_test[col] = X_test[col].fillna(median_val)

    fuel_mode = X_train["engine_fuel_type"].mode()[0]
    X_train["engine_fuel_type"] = X_train["engine_fuel_type"].fillna(fuel_mode)
    X_test["engine_fuel_type"] = X_test["engine_fuel_type"].fillna(fuel_mode)

    X_train["market_category"] = X_train["market_category"].fillna("Unknown")
    X_test["market_category"] = X_test["market_category"].fillna("Unknown")

    train = X_train.copy()
    train[TARGET] = y_train.values
    test = X_test.copy()
    test[TARGET] = y_test.values

    TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN_PATH, index=False)
    test.to_csv(TEST_PATH, index=False)

    print(f"Training data: {train.shape}")
    print(f"Testing data: {test.shape}")
    print(f"Saved: {TRAIN_PATH} and {TEST_PATH}")


if __name__ == "__main__":
    main()
