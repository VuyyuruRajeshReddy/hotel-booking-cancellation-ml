import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def load_config():
    config_path = ROOT / "configs" / "experiment.json"

    with config_path.open(encoding="utf-8-sig") as file:
        return json.load(file)


def load_data():
    config = load_config()["dataset"]
    path = ROOT / config["path"]

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)

    expected_shape = (
        config["expected_rows"],
        config["expected_columns"],
    )

    if df.shape != expected_shape:
        raise ValueError(f"Expected {expected_shape}, received {df.shape}")

    target = config["target"]

    if target not in df.columns:
        raise ValueError(f"Missing target column: {target}")

    if df[target].isna().any() or set(df[target].unique()) != {0, 1}:
        raise ValueError("Invalid target values")

    return df


def add_booking_dates(df):
    df = df.copy()

    months = {
        "January": 1,
        "February": 2,
        "March": 3,
        "April": 4,
        "May": 5,
        "June": 6,
        "July": 7,
        "August": 8,
        "September": 9,
        "October": 10,
        "November": 11,
        "December": 12,
    }

    df["arrival_date"] = pd.to_datetime(
        {
            "year": df["arrival_date_year"],
            "month": df["arrival_date_month"].map(months),
            "day": df["arrival_date_day_of_month"],
        }
    )

    # The dataset does not contain an explicit booking creation date.
    df["booking_date"] = df["arrival_date"] - pd.to_timedelta(df["lead_time"], unit="D")

    df["reservation_status_date"] = pd.to_datetime(df["reservation_status_date"])

    return df


def dataset_checksum():
    path = ROOT / load_config()["dataset"]["path"]

    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


if __name__ == "__main__":
    df = load_data()
    df = add_booking_dates(df)

    print(f"Dataset shape: {df.shape}")
    print(f"Cancellation rate: {df['is_canceled'].mean():.2%}")
    print(f"Duplicate rows: {df.duplicated().sum():,}")
    print(f"First booking: {df['booking_date'].min().date()}")
    print(f"Last booking: {df['booking_date'].max().date()}")
    print(f"SHA-256: {dataset_checksum()}")
