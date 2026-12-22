# Hotel Booking Cancellation Prediction

A machine learning project to predict hotel booking cancellations
and compare an independently developed model against a published
Kaggle solution.

## Objective

Predict cancellation probabilities to support hotel inventory
planning and occupancy forecasting.

## Dataset

Hotel Booking Demand:
https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand

## Models

- Model A: Published Random Forest baseline by Marcus Wingen.
- Model B: Independently developed challenger model.

## Methodology

- Exploratory data analysis
- Data leakage prevention
- Chronological dataset splitting
- Feature engineering and preprocessing
- Model training and evaluation
- Statistical performance comparison

## Technology Stack

Python 3.11, Pandas, NumPy, Scikit-learn, SciPy, Matplotlib,
Seaborn, Pytest, Ruff and GitHub.

## Local Setup

Create and activate a Python 3.11 virtual environment, then run:

    python -m pip install -e ".[dev]"

Download the dataset using the Kaggle CLI:

    kaggle datasets download -d jessemostipak/hotel-booking-demand -p data/raw --unzip

Run tests:

    python -m pytest -v

## Documentation

- [Dataset](docs/dataset.md)
- [Baseline Selection](docs/baseline_selection.md)
- [Experiment Design](docs/experiment_design.md)

## Results

Pending model training and evaluation.
