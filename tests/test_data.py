from pathlib import Path
import pandas as pd
import pytest

RAW_DATA_PATH = Path("data/raw/car_MSRP_cleaned.csv")
TRAIN_DATA_PATH = Path("data/processed/train.csv")
TEST_DATA_PATH = Path("data/processed/test.csv")

EXPECTED_FEATURES = [
    "make",
    "model",
    "year",
    "engine_fuel_type",
    "engine_hp",
    "engine_cylinders",
    "transmission_type",
    "driven_wheels",
    "number_of_doors",
    "market_category",
    "vehicle_size",
    "vehicle_style",
    "highway_mpg",
    "city_mpg",
    "popularity",
]
EXPECTED_TARGET = "msrp"


def test_raw_dataset_exists_and_valid():
    """Verify raw car MSRP dataset exists and contains expected standardized columns."""
    assert RAW_DATA_PATH.exists(), f"Raw dataset not found at {RAW_DATA_PATH}"
    df = pd.read_csv(RAW_DATA_PATH)

    df.rename(
        columns={"MSRP (Manufacturer's suggested retail Price)": "MSRP"},
        inplace=True,
    )
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )

    assert len(df) > 0, "Raw car MSRP dataset is empty"
    for col in EXPECTED_FEATURES + [EXPECTED_TARGET]:
        assert col in df.columns, f"Missing column '{col}' in raw data"

    assert df[EXPECTED_TARGET].notnull().all(), "Null values found in target 'msrp'"


def test_preprocessed_splits_exist_and_consistent():
    """Verify train and test sets exist, have no nulls, and preserve the 70/30 split."""
    assert TRAIN_DATA_PATH.exists(), f"Train set not found at {TRAIN_DATA_PATH}"
    assert TEST_DATA_PATH.exists(), f"Test set not found at {TEST_DATA_PATH}"

    train_df = pd.read_csv(TRAIN_DATA_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)

    total_rows = len(train_df) + len(test_df)
    assert total_rows > 0, "Combined processed splits are empty"

    # Verify approximate 70/30 split ratio
    train_ratio = len(train_df) / total_rows
    assert 0.68 <= train_ratio <= 0.72, f"Expected ~0.70 train ratio, got {train_ratio:.3f}"

    for col in EXPECTED_FEATURES + [EXPECTED_TARGET]:
        assert col in train_df.columns, f"Missing column '{col}' in train.csv"
        assert col in test_df.columns, f"Missing column '{col}' in test.csv"

    assert train_df[EXPECTED_FEATURES + [EXPECTED_TARGET]].isnull().sum().sum() == 0, (
        "Null values found in processed train set"
    )
    assert test_df[EXPECTED_FEATURES + [EXPECTED_TARGET]].isnull().sum().sum() == 0, (
        "Null values found in processed test set"
    )