# Validation Results

CatBoost achieved a ROC-AUC of 0.9328 compared with 0.8876
for Random Forest. It also trained faster and produced a
considerably smaller model file.

Random Forest achieved better recall and F1 at the default
threshold of 0.5. CatBoost had higher precision but missed
more cancellations at this threshold.

The results suggest that CatBoost ranks cancellation risks
more effectively, although its classification threshold
may need adjustment depending on business requirements.

Both models will be evaluated on the held-out test set
before drawing a final conclusion.
