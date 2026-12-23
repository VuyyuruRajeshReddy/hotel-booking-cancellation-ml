# Experiment Design

Model A: Published Random Forest baseline.
Model B: Independently developed model, with CatBoost as the
leading candidate.

Both models will use the same eligible records, prediction-time
information and held-out test set.

An approximate booking date will be calculated from the arrival
date and lead time.

Proposed split:
- Training: 70%
- Validation: 15%
- Test: 15%

The split will be chronological, with label availability checked
before model training and validation.

Primary metric: ROC-AUC.

Secondary metrics: Average Precision, Accuracy, Precision,
Recall, F1 Score and Brier Score.

H0: Model B does not improve ROC-AUC over Model A.
H1: Model B achieves higher ROC-AUC than Model A.

Paired bootstrap resampling will estimate the performance
difference and its confidence interval.

The test set will not be used for model selection or tuning.

This is an offline model comparison, not a live production
A/B test.

## Data preparation

Removed 180 bookings without guests and retained duplicate
records because unique booking identifiers are unavailable.

The chronological split produced:

| Dataset | Records | Cancellation rate |
|---|---:|---:|
| Training | 74,203 | 39.33% |
| Validation | 9,670 | 57.13% |
| Test | 18,012 | 29.94% |

Another 17,325 records were excluded because their outcomes
were not available before the relevant evaluation period.

The cancellation rates differ noticeably across the three
periods. This may affect model performance and calibration.
Label availability filtering may also introduce selection bias.

Both models will use the same partitions.
