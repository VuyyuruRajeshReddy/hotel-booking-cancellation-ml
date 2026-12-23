# Hotel Booking Cancellation Prediction

Predicting hotel booking cancellations using machine learning
and comparing an independently developed approach against a
published Kaggle solution.

## Problem

Booking cancellations affect hotel occupancy, revenue forecasting
and inventory planning. This project explores whether CatBoost
with additional booking-related features can outperform an
existing Random Forest approach.

## Dataset

[Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)

- 119,390 hotel bookings
- City and resort hotels
- 37.04% cancellation rate
- Target variable: is_canceled

## Approach

- Explored and validated the dataset.
- Removed features with potential data leakage.
- Reconstructed booking dates for chronological splitting.
- Adapted a published Random Forest solution as the baseline.
- Developed a CatBoost model with additional features.
- Compared both models on the same held-out test records.
- Used paired bootstrap resampling to assess ROC-AUC improvement.

## Results

| Metric | Random Forest | CatBoost |
|---|---:|---:|
| Validation ROC-AUC | 0.8876 | 0.9328 |
| Test ROC-AUC | 0.7266 | 0.7195 |
| Average Precision | 0.5211 | 0.5058 |
| Accuracy | 0.7218 | 0.7129 |
| Precision | 0.5616 | 0.8016 |
| Recall | 0.3230 | 0.0547 |
| F1 Score | 0.4101 | 0.1024 |
| Training time (seconds) | 28.61 | 3.93 |

CatBoost performed better during validation, but Random Forest
generalized better to the held-out test period.

The paired bootstrap analysis did not support the hypothesis
that CatBoost improved ROC-AUC over Random Forest (p = 0.9830).

CatBoost was faster and considerably smaller, but its low recall
at the default threshold remains a concern.

![Model comparison](reports/figures/test_metric_comparison.png)

## Project structure

    configs/              Experiment settings
    data/                 Local raw and processed data
    docs/                 Dataset and experiment notes
    src/hotel_cancellation/
        data.py           Data loading and validation
        eda.py            Exploratory analysis
        preprocessing.py  Feature engineering and splitting
        train.py          Model training
        evaluate.py       Evaluation and statistical testing
    tests/                Unit tests
    reports/              Results, charts and final report
    artifacts/            Locally trained models

## Getting started

Python 3.11 is required.

Create a virtual environment:

    python -m venv .venv

Activate it on Windows:

    .\.venv\Scripts\Activate.ps1

Install dependencies:

    python -m pip install -r requirements-lock.txt
    python -m pip install -e . --no-deps

Configure Kaggle credentials and download the dataset:

    kaggle datasets download -d jessemostipak/hotel-booking-demand -p data/raw --unzip

Run the experiment from the project root:

    python -m hotel_cancellation.data
    python -m hotel_cancellation.eda
    python -m hotel_cancellation.preprocessing
    python -m hotel_cancellation.train
    python -m hotel_cancellation.evaluate

Run unit tests:

    python -m pytest -v

## Technology stack

Python, Pandas, NumPy, Scikit-learn, CatBoost, SciPy,
Matplotlib, Seaborn, Joblib, Pytest, Ruff and GitHub Actions.

## Documentation

- [Dataset](docs/dataset.md)
- [Baseline selection](docs/baseline_selection.md)
- [Experiment design](docs/experiment_design.md)
- [EDA findings](reports/eda_summary.md)
- [Validation results](reports/validation_summary.md)
- [Final report](reports/final_report.md)

## Published baseline

Marcus Wingen:
[EDA of bookings and ML to predict cancelations](https://www.kaggle.com/code/marcuswingen/eda-of-bookings-and-ml-to-predict-cancelations)

The baseline was adapted to the chronological split and feature
restrictions used in this experiment.

Raw data and trained model files are excluded from version control.

## Data attribution

The Hotel Booking Demand dataset is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Original publication: Antonio, Almeida and Nunes (2019),
[Hotel booking demand datasets](https://doi.org/10.1016/j.dib.2018.11.126).

The dataset was modified through cleaning, feature engineering
and chronological splitting for this experiment.

## License

The original source code and documentation in this repository
are licensed under the [MIT License](LICENSE).

The Hotel Booking Demand dataset is separately licensed under
Creative Commons Attribution 4.0 International (CC BY 4.0).

Third-party dependencies and reference materials retain their
respective licenses. The original Kaggle notebooks and datasets
are not redistributed through this repository.
