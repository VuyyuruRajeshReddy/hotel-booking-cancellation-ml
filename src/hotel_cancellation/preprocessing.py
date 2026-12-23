from hotel_cancellation.data import ROOT, add_booking_dates, load_config, load_data

TARGET = "is_canceled"

NUMERIC_FEATURES = [
    "lead_time",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
]

CATEGORICAL_FEATURES = [
    "hotel",
    "arrival_date_month",
    "meal",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "customer_type",
    "agent",
]

BASE_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

ENGINEERED_FEATURES = [
    "total_guests",
    "total_nights",
    "is_family",
    "is_weekend_only",
    "booking_month",
    "booking_day_of_week",
    "lead_time_log",
]


def prepare_data(df):
    df = add_booking_dates(df)

    df["children"] = df["children"].fillna(0)

    df["total_guests"] = df["adults"] + df["children"] + df["babies"]

    # Remove bookings that do not contain any guests.
    df = df.loc[df["total_guests"] > 0].copy()

    df["agent"] = (
        df["agent"].fillna(-1).astype(int).astype(str).replace("-1", "Unknown")
    )

    for column in CATEGORICAL_FEATURES:
        df[column] = df[column].fillna("Unknown").astype(str)

    return df.sort_values("booking_date").reset_index(drop=True)


def engineer_features(df):
    import numpy as np

    df = df.copy()

    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]

    df["is_family"] = ((df["children"] + df["babies"]) > 0).astype(int)

    df["is_weekend_only"] = (
        (df["stays_in_week_nights"] == 0) & (df["stays_in_weekend_nights"] > 0)
    ).astype(int)

    df["booking_month"] = df["booking_date"].dt.month
    df["booking_day_of_week"] = df["booking_date"].dt.day_of_week
    df["lead_time_log"] = np.log1p(df["lead_time"])

    return df


def chronological_split(df):
    config = load_config()["split"]

    df = df.sort_values("booking_date").reset_index(drop=True)

    train_end = df["booking_date"].iloc[int(len(df) * config["train"])]

    validation_end = df["booking_date"].iloc[
        int(len(df) * (config["train"] + config["validation"]))
    ]

    # Only use outcomes that were known before the next period.
    train = df.loc[
        (df["booking_date"] < train_end) & (df["reservation_status_date"] < train_end)
    ].copy()

    validation = df.loc[
        (df["booking_date"] >= train_end)
        & (df["booking_date"] < validation_end)
        & (df["reservation_status_date"] < validation_end)
    ].copy()

    test = df.loc[df["booking_date"] >= validation_end].copy()

    return train, validation, test


def get_xy(df, engineered=False):
    features = BASE_FEATURES.copy()

    if engineered:
        features += ENGINEERED_FEATURES

    return df[features].copy(), df[TARGET].copy()


def save_splits(train, validation, test):
    output = ROOT / "data" / "processed"
    output.mkdir(parents=True, exist_ok=True)

    for name, split in [
        ("train", train),
        ("validation", validation),
        ("test", test),
    ]:
        split.to_csv(output / f"{name}.csv", index=False)


def main():
    raw = load_data()
    df = engineer_features(prepare_data(raw))

    train, validation, test = chronological_split(df)

    print(f"Original records: {len(raw):,}")
    print(f"After cleaning: {len(df):,}")
    print(f"Base features: {len(BASE_FEATURES)}")
    print(f"Engineered features: {len(ENGINEERED_FEATURES)}")

    for name, split in [
        ("Train", train),
        ("Validation", validation),
        ("Test", test),
    ]:
        print(f"\n{name}")
        print(f"Records: {len(split):,}")
        print(f"Start: {split['booking_date'].min().date()}")
        print(f"End: {split['booking_date'].max().date()}")
        print(f"Cancellation rate: {split[TARGET].mean():.2%}")

    retained = len(train) + len(validation) + len(test)

    print(f"\nRecords retained: {retained:,}")
    print(f"Excluded by label availability: {len(df) - retained:,}")

    save_splits(train, validation, test)
    print("\nSaved splits to data/processed")


if __name__ == "__main__":
    main()
