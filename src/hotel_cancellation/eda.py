import matplotlib.pyplot as plt
import seaborn as sns

from hotel_cancellation.data import (
    ROOT,
    add_booking_dates,
    dataset_checksum,
    load_data,
)

FIGURES = ROOT / "reports" / "figures"


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(FIGURES / filename, dpi=150, bbox_inches="tight")
    plt.close()


def run_eda():
    df = add_booking_dates(load_data())
    FIGURES.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")

    print("\nDataset overview")
    print(df.shape)
    print(df.dtypes)

    print("\nTarget distribution")
    print(df["is_canceled"].value_counts())
    print(f"Cancellation rate: {df['is_canceled'].mean():.2%}")

    print("\nMissing values")
    missing = df.isna().sum()
    print(missing[missing > 0].sort_values(ascending=False))

    print("\nDuplicate rows")
    print(df.duplicated().sum())

    print("\nBookings with no guests")
    guests = df[["adults", "children", "babies"]].fillna(0).sum(axis=1)
    print((guests == 0).sum())

    print("\nNumerical summary")
    print(df[["lead_time", "adr", "adults", "children"]].describe())

    print("\nCancellation rate by hotel")
    print(df.groupby("hotel")["is_canceled"].agg(["count", "mean"]))

    print("\nCancellation rate by deposit type")
    print(df.groupby("deposit_type")["is_canceled"].agg(["count", "mean"]))

    print("\nBooking date range")
    print(df["booking_date"].min(), df["booking_date"].max())

    print("\nOutcome date range")
    print(
        df["reservation_status_date"].min(),
        df["reservation_status_date"].max(),
    )

    print("\nDataset checksum")
    print(dataset_checksum())

    # Target distribution
    plt.figure(figsize=(7, 5))
    ax = sns.countplot(data=df, x="is_canceled")
    ax.set_xticks([0, 1], ["Not cancelled", "Cancelled"])
    ax.set_title("Booking cancellation distribution")
    ax.set_xlabel("")
    ax.set_ylabel("Bookings")

    for container in ax.containers:
        ax.bar_label(container)

    save_plot("target_distribution.png")

    # Missing values
    missing_pct = df.isna().mean().mul(100)
    missing_pct = missing_pct[missing_pct > 0].sort_values()

    plt.figure(figsize=(8, 5))
    missing_pct.plot(kind="barh")
    plt.title("Missing values by feature")
    plt.xlabel("Missing values (%)")
    save_plot("missing_values.png")

    # Cancellation rate by hotel
    plt.figure(figsize=(7, 5))
    sns.barplot(
        data=df,
        x="hotel",
        y="is_canceled",
        errorbar=None,
    )
    plt.title("Cancellation rate by hotel type")
    plt.xlabel("Hotel type")
    plt.ylabel("Cancellation rate")
    plt.ylim(0, 1)
    save_plot("cancellation_by_hotel.png")

    # Booking lead time
    plt.figure(figsize=(9, 5))
    sns.histplot(
        data=df,
        x="lead_time",
        hue="is_canceled",
        bins=50,
        stat="density",
        common_norm=False,
        element="step",
    )
    plt.title("Lead time by cancellation status")
    plt.xlabel("Lead time (days)")
    save_plot("lead_time_distribution.png")

    # Cancellation rate by market segment
    segment_rates = df.groupby("market_segment")["is_canceled"].mean().sort_values()

    plt.figure(figsize=(9, 5))
    segment_rates.plot(kind="barh")
    plt.title("Cancellation rate by market segment")
    plt.xlabel("Cancellation rate")
    save_plot("cancellation_by_segment.png")

    # Monthly cancellation trend based on reconstructed booking dates
    monthly = (
        df.set_index("booking_date")
        .resample("MS")["is_canceled"]
        .agg(["mean", "count"])
    )

    # Avoid plotting rates based on very few bookings.
    monthly = monthly[monthly["count"] >= 100]

    plt.figure(figsize=(11, 5))
    plt.plot(monthly.index, monthly["mean"], marker="o")
    plt.title("Monthly cancellation trend")
    plt.xlabel("Booking month")
    plt.ylabel("Cancellation rate")
    plt.xticks(rotation=45)
    save_plot("monthly_cancellation_trend.png")

    print(f"\nEDA charts saved to {FIGURES}")


if __name__ == "__main__":
    run_eda()
