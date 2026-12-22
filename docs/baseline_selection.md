# Baseline Selection

Three published Kaggle solutions were shortlisted:

1. Marcus Wingen - EDA of bookings and ML to predict cancelations
2. Nitesh Yadav - Hotel Booking Prediction (99.5% acc)
3. Utku Engin - EDA, Various ML Models and NN with ROC Curves

Selected baseline: Marcus Wingen's Random Forest.

Source:
https://www.kaggle.com/code/marcuswingen/eda-of-bookings-and-ml-to-predict-cancelations

The solution was selected for its structured preprocessing,
explicit feature selection and reproducible model configuration.

Random Forest parameters:
- n_estimators: 160
- max_features: 0.4
- min_samples_split: 2
- random_state: 0

The author reports approximately 86.64% accuracy for a
Random Forest experiment using shuffled cross-validation.

The 99.5% accuracy notebook was not selected because it
retains features derived from reservation_status_date,
which introduces future information.

The selected baseline will be adapted to our common
chronological split and leakage-aware feature restrictions.

Published results have not yet been independently reproduced.
Notebook reuse permissions are pending verification.
