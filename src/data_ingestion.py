from pathlib import Path
import pandas as pd

RAW_PATH = Path("data/raw/car_MSRP_cleaned.csv")
OUTPUT_PATH = Path("data/ingested/car_price.csv")

REQUIRED_COLUMNS = [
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
    "msrp",
]


def main():
    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_PATH}. Put car_MSRP_cleaned.csv at this location."
        )

    data = pd.read_csv(RAW_PATH)

    data.rename(
        columns={"MSRP (Manufacturer's suggested retail Price)": "MSRP"},
        inplace=True,
    )
    data.columns = (
        data.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )

    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    data = data[REQUIRED_COLUMNS].copy()

    if data.empty:
        raise ValueError("The input dataset is empty.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT_PATH, index=False)

    print(f"Data ingestion completed: {data.shape[0]} rows, {data.shape[1]} columns")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
