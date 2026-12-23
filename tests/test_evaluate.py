import numpy as np

from hotel_cancellation.evaluate import (
    calculate_metrics,
    paired_bootstrap,
)


def test_perfect_predictions():
    y_true = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.8, 0.9])

    metrics = calculate_metrics(y_true, probabilities)

    assert metrics["roc_auc"] == 1.0
    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0


def test_identical_models():
    y_true = np.array([0, 0, 1, 1, 0, 1])
    probabilities = np.array([0.1, 0.3, 0.7, 0.9, 0.2, 0.8])

    results, _ = paired_bootstrap(
        y_true,
        probabilities,
        probabilities,
        iterations=100,
    )

    assert results["observed_auc_difference"] == 0.0
    assert results["ci_lower"] == 0.0
    assert results["ci_upper"] == 0.0
    assert not results["significant_improvement"]
