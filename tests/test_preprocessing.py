import pandas as pd

from hotel_cancellation.preprocessing import (
    BASE_FEATURES,
    ENGINEERED_FEATURES,
    chronological_split,
    engineer_features,
)


def test_no_leakage_features():
    excluded = {
        "is_canceled",
        "reservation_status",
        "reservation_status_date",
        "assigned_room_type",
        "booking_changes",
        "days_in_waiting_list",
    }

    features = set(BASE_FEATURES + ENGINEERED_FEATURES)

    assert not features.intersection(excluded)


def test_feature_engineering():
    df = pd.DataFrame(
        {
            "stays_in_weekend_nights": [2],
            "stays_in_week_nights": [3],
            "children": [1],
            "babies": [0],
            "lead_time": [30],
            "booking_date": pd.to_datetime(["2017-01-01"]),
        }
    )

    result = engineer_features(df)

    assert result["total_nights"].iloc[0] == 5
    assert result["is_family"].iloc[0] == 1
    assert result["is_weekend_only"].iloc[0] == 0
    assert result["booking_month"].iloc[0] == 1


def test_chronological_split():
    dates = pd.date_range("2017-01-01", periods=100)

    df = pd.DataFrame(
        {
            "booking_date": dates,
            "reservation_status_date": dates + pd.Timedelta(days=2),
        }
    )

    train, validation, test = chronological_split(df)

    assert train["booking_date"].max() < validation["booking_date"].min()

    assert validation["booking_date"].max() < test["booking_date"].min()

    assert train["reservation_status_date"].max() < validation["booking_date"].min()

    assert validation["reservation_status_date"].max() < test["booking_date"].min()
