# Exploratory Data Analysis

The dataset contains 119,390 bookings, of which 37.04% were
cancelled. City hotels have a higher cancellation rate (41.73%)
than resort hotels (27.76%).

The company column is missing for over 94% of bookings.
Missing values in agent, country and children are less severe.

There are 31,994 duplicate rows. Since booking identifiers are
unavailable, these may include legitimate separate reservations
and will not be removed automatically.

We also found 180 bookings without guests, a negative daily
room rate and an unusually high maximum daily rate of 5,400.

Non-refundable bookings have a cancellation rate of 99.36%.
This feature requires further investigation before it can be
used for initial-booking predictions.

Booking dates reconstructed from arrival dates and lead time
range from June 2013 to August 2017.

The EDA charts are available in reports/figures.

Dataset SHA-256:
7c2ae42a7353905ea136e5c2287f17c92c5435826598bfbb8491c6f0c7b1fc06
