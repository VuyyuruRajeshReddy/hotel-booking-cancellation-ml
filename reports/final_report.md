# Hotel Booking Cancellation Prediction

## Objective

The goal was to predict hotel booking cancellations and
compare a published Kaggle solution with an independently
developed machine learning approach.

Reliable cancellation predictions could help hotels improve
occupancy forecasts and inventory planning.

## Dataset

The Hotel Booking Demand dataset contains 119,390 bookings
from city and resort hotels. Around 37% were cancelled.

Initial analysis showed differences in cancellation rates
across hotel types, market segments and booking periods.

We removed 180 bookings without guests and retained duplicate
records because unique reservation identifiers were unavailable.

## Approach

Model A was adapted from Marcus Wingen's published Random
Forest solution on Kaggle.

Model B used CatBoost with seven additional features derived
from booking dates, guest counts and stay duration.

Features containing future information or uncertain booking-time
availability were excluded from both models.

Rather than randomly splitting the data, we reconstructed
booking dates using arrival dates and lead times. This allowed
us to evaluate the models on a later booking period.

The final experiment used 74,203 training records, 9,670
validation records and 18,012 test records.

Another 17,325 records were excluded because their outcomes
were unavailable before the relevant evaluation period.

## Model comparison

| Metric | Random Forest | CatBoost |
|---|---:|---:|
| Validation ROC-AUC | 0.8876 | 0.9328 |
| Test ROC-AUC | 0.7266 | 0.7195 |
| Average Precision | 0.5211 | 0.5058 |
| Accuracy | 0.7218 | 0.7129 |
| Precision | 0.5616 | 0.8016 |
| Recall | 0.3230 | 0.0547 |
| F1 Score | 0.4101 | 0.1024 |
| Brier Score | 0.1836 | 0.2016 |
| Log Loss | 0.5818 | 0.5925 |
| Training time (seconds) | 28.61 | 3.93 |
| Model size | 256.89 MB | 44.70 KB |

CatBoost performed better during validation, but Random
Forest achieved better results on the later test period.

Although CatBoost had higher precision, its recall was
considerably lower at the default classification threshold.

CatBoost was faster to train and produced a much smaller
model artifact, making it attractive from an operational
perspective.

## Statistical comparison

The hypothesis was that CatBoost would achieve a higher
ROC-AUC than Random Forest.

A paired bootstrap with 2,000 iterations was performed
using predictions from the same test records.

- ROC-AUC difference (CatBoost - Random Forest): -0.00715
- 95% confidence interval: [-0.01362, -0.00080]
- One-sided p-value: 0.9830
- Significance level: 0.05

The experiment did not provide evidence that CatBoost
outperformed Random Forest. We therefore failed to reject
the null hypothesis.

## Discussion

The most interesting finding was the difference between
validation and test performance.

The cancellation rate was 39.33% in training, 57.13% in
validation and 29.94% in testing. Changes in booking behavior
and the label availability filtering may have contributed
to the performance decline.

Random Forest was more effective at identifying cancellations
and produced better probability scores on the test set.

CatBoost's smaller model size and faster training remain
useful advantages, but its low recall limits its practical
use at the current threshold.

## Limitations

- Booking dates were reconstructed rather than directly recorded.
- Historical feature availability could not be fully verified.
- Label availability filtering may introduce selection bias.
- Duplicate records and correlated bookings may affect bootstrap
  confidence intervals.
- The initial EDA included descriptive statistics from the
  full dataset.
- The published baseline was adapted rather than reproduced
  exactly under its original experimental conditions.
- The two approaches differ in both algorithms and features.
- This was an offline comparison, not a randomized live A/B test.

## Future improvements

- Use rolling chronological validation across multiple periods.
- Investigate seasonal changes and booking distribution shifts.
- Select classification thresholds based on cancellation costs.
- Evaluate probability calibration using development data.
- Investigate duplicate bookings using reservation identifiers.
- Use time-block bootstrap to account for temporal dependence.
- Compare both algorithms using identical feature sets.

## Conclusion

Random Forest performed better on the held-out test set
despite CatBoost's stronger validation performance.

The experiment demonstrates why model selection should
consider temporal generalization rather than relying solely
on validation scores.

Random Forest is the preferred candidate for further
development, while CatBoost remains worth investigating
because of its computational efficiency.

Neither model should be deployed without additional
validation and business-specific threshold selection.

## Reference

Marcus Wingen - EDA of bookings and ML to predict cancelations

https://www.kaggle.com/code/marcuswingen/eda-of-bookings-and-ml-to-predict-cancelations

## Evaluation charts

### ROC curves

![ROC curves](figures/test_roc_curves.png)

### Precision-recall curves

![Precision-recall curves](figures/test_precision_recall.png)

### Confusion matrices

![Confusion matrices](figures/test_confusion_matrices.png)

### Probability calibration

![Calibration](figures/test_calibration.png)

### Metric comparison

![Metric comparison](figures/test_metric_comparison.png)

### Statistical comparison

![Bootstrap distribution](figures/bootstrap_auc_difference.png)
