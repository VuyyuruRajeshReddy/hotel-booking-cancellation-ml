import pandas as pd

from hotel_cancellation.data import add_booking_dates, load_config


def test_config():
    config = load_config()

    assert config["dataset"]["target"] == "is_canceled"
    assert config["random_seed"] == 42


def test_booking_date_calculation():
    df = pd.DataFrame(
        {
            "arrival_date_year": [2017],
            "arrival_date_month": ["August"],
            "arrival_date_day_of_month": [20],
            "lead_time": [10],
            "reservation_status_date": ["2017-08-15"],
        }
    )

    result = add_booking_dates(df)

    assert result["arrival_date"].iloc[0] == pd.Timestamp("2017-08-20")
    assert result["booking_date"].iloc[0] == pd.Timestamp("2017-08-10")
