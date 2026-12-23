import time

import joblib
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from hotel_cancellation.data import ROOT, load_config
from hotel_cancellation.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    get_xy,
)

ARTIFACTS = ROOT / "artifacts"
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"


def load_split(name):
    df = pd.read_csv(PROCESSED / f"{name}.csv")

    for column in CATEGORICAL_FEATURES:
        df[column] = df[column].fillna("Unknown").astype(str)

    return df


def build_baseline():
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_pipeline = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="Unknown",
                ),
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore"),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        [
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    model = RandomForestClassifier(**load_config()["baseline"])

    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def build_challenger():
    return CatBoostClassifier(
        iterations=1000,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=5,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=42,
        cat_features=CATEGORICAL_FEATURES,
        early_stopping_rounds=50,
        verbose=100,
        allow_writing_files=False,
        thread_count=-1,
    )


def evaluate_validation(model, X, y, name):
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    return {
        "model": name,
        "roc_auc": roc_auc_score(y, probabilities),
        "average_precision": average_precision_score(y, probabilities),
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1": f1_score(y, predictions, zero_division=0),
    }


def train_models():
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    train = load_split("train")
    validation = load_split("validation")

    results = []

    # Model A: adapted Random Forest baseline
    print("\nTraining Random Forest...")

    X_train, y_train = get_xy(train)
    X_val, y_val = get_xy(validation)

    baseline = build_baseline()

    start = time.perf_counter()
    baseline.fit(X_train, y_train)
    elapsed = time.perf_counter() - start

    metrics = evaluate_validation(baseline, X_val, y_val, "Random Forest")

    metrics["training_seconds"] = elapsed
    results.append(metrics)

    joblib.dump(
        baseline,
        ARTIFACTS / "random_forest.joblib",
    )

    print(f"Random Forest trained in {elapsed:.2f} seconds")

    # Model B: CatBoost with engineered features
    print("\nTraining CatBoost...")

    X_train, y_train = get_xy(train, engineered=True)
    X_val, y_val = get_xy(validation, engineered=True)

    challenger = build_challenger()

    start = time.perf_counter()

    challenger.fit(
        X_train,
        y_train,
        eval_set=(X_val, y_val),
        use_best_model=True,
    )

    elapsed = time.perf_counter() - start

    metrics = evaluate_validation(challenger, X_val, y_val, "CatBoost")

    metrics["training_seconds"] = elapsed
    results.append(metrics)

    challenger.save_model(str(ARTIFACTS / "catboost.cbm"))

    print(f"CatBoost trained in {elapsed:.2f} seconds")
    print(f"Best iteration: {challenger.get_best_iteration()}")

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        REPORTS / "validation_metrics.csv",
        index=False,
    )

    print("\nValidation results")
    print(results_df.round(4).to_string(index=False))

    print("\nModels saved to artifacts/")
    print("Validation results saved to reports/")


if __name__ == "__main__":
    train_models()
