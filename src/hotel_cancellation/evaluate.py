import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from hotel_cancellation.data import ROOT, load_config
from hotel_cancellation.preprocessing import get_xy
from hotel_cancellation.train import load_split

ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"


def calculate_metrics(y_true, probabilities, threshold=0.5):
    predictions = (probabilities >= threshold).astype(int)

    return {
        "roc_auc": roc_auc_score(y_true, probabilities),
        "average_precision": average_precision_score(y_true, probabilities),
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1": f1_score(y_true, predictions, zero_division=0),
        "brier_score": brier_score_loss(y_true, probabilities),
        "log_loss": log_loss(y_true, probabilities),
    }


def paired_bootstrap(
    y_true,
    baseline_probs,
    challenger_probs,
    iterations=2000,
    confidence=0.95,
    seed=42,
):
    y_true = np.asarray(y_true)
    baseline_probs = np.asarray(baseline_probs)
    challenger_probs = np.asarray(challenger_probs)

    rng = np.random.default_rng(seed)

    observed_difference = roc_auc_score(y_true, challenger_probs) - roc_auc_score(
        y_true, baseline_probs
    )

    differences = []

    # Resample the same bookings for both models.
    for _ in range(iterations):
        indices = rng.integers(0, len(y_true), len(y_true))
        sample_y = y_true[indices]

        if len(np.unique(sample_y)) < 2:
            continue

        baseline_auc = roc_auc_score(sample_y, baseline_probs[indices])

        challenger_auc = roc_auc_score(sample_y, challenger_probs[indices])

        differences.append(challenger_auc - baseline_auc)

    differences = np.asarray(differences)

    alpha = 1 - confidence

    lower, upper = np.quantile(differences, [alpha / 2, 1 - alpha / 2])

    # Center the bootstrap distribution around the null hypothesis.
    centered = differences - observed_difference

    p_value = (np.sum(centered >= observed_difference) + 1) / (len(differences) + 1)

    results = {
        "observed_auc_difference": float(observed_difference),
        "confidence_level": confidence,
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "one_sided_p_value": float(p_value),
        "bootstrap_iterations": len(differences),
        "significant_improvement": bool(observed_difference > 0 and p_value < 0.05),
    }

    return results, differences


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(
        FIGURES / filename,
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()


def plot_comparison(y_true, probabilities, metrics, threshold):
    # ROC curves
    _, ax = plt.subplots(figsize=(7, 6))

    for name, probs in probabilities.items():
        RocCurveDisplay.from_predictions(y_true, probs, name=name, ax=ax)

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_title("ROC curves - held-out test set")
    save_plot("test_roc_curves.png")

    # Precision-recall curves
    _, ax = plt.subplots(figsize=(7, 6))

    for name, probs in probabilities.items():
        PrecisionRecallDisplay.from_predictions(y_true, probs, name=name, ax=ax)

    ax.axhline(
        np.mean(y_true),
        linestyle="--",
        color="gray",
        label="Positive class rate",
    )

    ax.legend()
    ax.set_title("Precision-recall curves")
    save_plot("test_precision_recall.png")

    # Confusion matrices
    _, axes = plt.subplots(1, 2, figsize=(11, 5))

    for ax, (name, probs) in zip(axes, probabilities.items()):
        predictions = (probs >= threshold).astype(int)

        ConfusionMatrixDisplay.from_predictions(
            y_true,
            predictions,
            display_labels=["Not cancelled", "Cancelled"],
            cmap="Blues",
            colorbar=False,
            ax=ax,
        )

        ax.set_title(name)

    save_plot("test_confusion_matrices.png")

    # Probability calibration
    _, ax = plt.subplots(figsize=(7, 6))

    for name, probs in probabilities.items():
        CalibrationDisplay.from_predictions(
            y_true,
            probs,
            n_bins=10,
            strategy="quantile",
            name=name,
            ax=ax,
        )

    ax.set_title("Probability calibration")
    save_plot("test_calibration.png")

    # Metric comparison
    columns = [
        "roc_auc",
        "average_precision",
        "accuracy",
        "precision",
        "recall",
        "f1",
    ]

    metrics.set_index("model")[columns].T.plot(kind="bar", figsize=(11, 6))

    plt.title("Test performance comparison")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.xticks(rotation=25)
    save_plot("test_metric_comparison.png")


def plot_bootstrap(results, differences):
    plt.figure(figsize=(8, 5))

    plt.hist(differences, bins=40, edgecolor="white")

    plt.axvline(
        0,
        color="black",
        linestyle="--",
        label="No improvement",
    )

    plt.axvline(
        results["observed_auc_difference"],
        color="green",
        label="Observed difference",
    )

    plt.axvline(
        results["ci_lower"],
        color="red",
        linestyle=":",
        label="95% confidence interval",
    )

    plt.axvline(
        results["ci_upper"],
        color="red",
        linestyle=":",
    )

    plt.xlabel("ROC-AUC difference (CatBoost - Random Forest)")
    plt.ylabel("Frequency")
    plt.title("Paired bootstrap distribution")
    plt.legend()

    save_plot("bootstrap_auc_difference.png")


def evaluate_models():
    FIGURES.mkdir(parents=True, exist_ok=True)

    config = load_config()
    settings = config["evaluation"]
    threshold = settings["threshold"]

    test = load_split("test")

    X_base, y_test = get_xy(test)
    X_challenger, _ = get_xy(test, engineered=True)

    baseline = joblib.load(ARTIFACTS / "random_forest.joblib")

    challenger = CatBoostClassifier()
    challenger.load_model(str(ARTIFACTS / "catboost.cbm"))

    probabilities = {
        "Random Forest": baseline.predict_proba(X_base)[:, 1],
        "CatBoost": challenger.predict_proba(X_challenger)[:, 1],
    }

    rows = []

    for name, probs in probabilities.items():
        rows.append(
            {
                "model": name,
                **calculate_metrics(y_test, probs, threshold),
            }
        )

    metrics = pd.DataFrame(rows)

    metrics.to_csv(REPORTS / "test_metrics.csv", index=False)

    print("\nHeld-out test results")
    print(f"Test records: {len(test):,}")
    print(metrics.round(4).to_string(index=False))

    plot_comparison(y_test, probabilities, metrics, threshold)

    print("\nRunning paired bootstrap...")

    results, differences = paired_bootstrap(
        y_test,
        probabilities["Random Forest"],
        probabilities["CatBoost"],
        iterations=settings["bootstrap_iterations"],
        confidence=settings["confidence_level"],
        seed=config["random_seed"],
    )

    with (REPORTS / "statistical_results.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    plot_bootstrap(results, differences)

    print("\nStatistical comparison")
    print(json.dumps(results, indent=2))

    print("\nEvaluation completed.")
    print(f"Results saved to {REPORTS}")


if __name__ == "__main__":
    evaluate_models()
