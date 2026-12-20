# Findings, Interpretation and Limitations

All numbers come from the scripts in `ml/` and are stored in `ml/results/`.
Test set = 8,565 asteroids the models never saw (20% stratified split, `random_state=42`).

## 1. Data understanding and cleaning
- 43,000 raw rows, 14 columns, no duplicate rows or ids. 42,821 rows remain after cleaning.
- Removed: 168 rows with H = 99.99 (a placeholder for "unknown") and 11 rows with missing H.
- Not used as features: identifiers, `diameter_*` (computed from H), `orbital_period_days`
  (correlation 0.99 with semi-major axis), `is_sentry_object` (same NASA analysis as the label)
  and `data_arc_days` (how long an object was observed, not an orbit property).
- Only **6.4%** of asteroids are hazardous. Always answering "not hazardous" is 93.6% accurate,
  so accuracy is not used to judge models. The main metric is **F1 of the hazardous class**.

## 2. Exploratory analysis (Q1 to Q4)
- **Size dominates.** 99% of hazardous asteroids (2,727 of 2,759) have H <= 22 (large objects); the
  Spearman correlation of H with the flag is -0.31, the strongest of any single variable.
- **Orbit groups differ a lot.** Hazardous share: Apollo 9.7%, Aten 6.3%, Amor 1.2%
  (Amor orbits approach Earth but do not cross it). Atira shows 21% but has only 42 objects, so
  that number is unreliable.
- Hazardous asteroids have smaller perihelion distance (they reach closer to the Sun, so more
  often into Earth's orbit band) and higher eccentricity.
- `data_arc_days` correlates with the flag (0.29). This is an **observation effect**: big and
  close-approaching asteroids are watched for longer. It was deliberately kept out of the model.

## 3. Modeling (Q5, Q6)
Test results, orbit + H:

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| **Random Forest** | 0.442 | 0.851 | **0.582** | 0.969 |
| KNN | 0.679 | 0.471 | 0.556 | 0.954 |
| Gradient Boosting | 0.384 | 0.966 | 0.550 | 0.967 |
| Logistic Regression (base) | 0.378 | 0.978 | 0.545 | 0.959 |
| Decision Tree | 0.431 | 0.730 | 0.542 | 0.839 |

- **Preprocessing experiments** (33 trials, `ml/00b_preprocessing_experiments.py`): a power
  transform plus class weighting lifted Logistic Regression from 0.385 to 0.534 and KNN from 0.486
  to 0.553 (cross-validated F1). Tree models did not change, because trees do not care about
  feature scale.
- **Without H, every model collapses** from about 0.55-0.58 to about 0.22-0.25 F1. Size is half of
  NASA's rule, so orbit alone cannot reproduce the flag.
- Random Forest feature importance: H 0.38, `h_le_22` 0.31, radial gap 0.12, perihelion 0.12,
  inclination 0.04, log semi-major axis 0.03.
- The models differ in **error type**: Logistic Regression and Gradient Boosting find almost every
  hazardous asteroid (recall 0.97-0.98) but raise many false alarms; KNN is the opposite (precision
  0.68, recall 0.47). Random Forest balances both and has the best F1, so the app uses it.

## 4. Unsupervised learning (Q7)
K-Means on orbit shape only (a, e, i; k = 3 chosen by best silhouette score 0.39). The clusters
do **not** match the textbook NEO groups (adjusted Rand index 0.03). They split mainly by
inclination and orbit size: the cluster with high inclination (mean 30 degrees) and larger objects has
the highest hazardous share (8.9%), the compact low-inclination cluster the lowest (3.6%).
Interpretation: the Atira/Aten/Apollo/Amor groups are defined relative to Earth's orbit, which is not
the same as the natural grouping of orbit shapes.

## 5. How this answers the project question
Yes, partly. NASA's classification can be reproduced with about 0.58 F1 / 0.97 ROC-AUC from orbit
and size, and size is the most important ingredient. It cannot be reproduced much better because
the key quantity (MOID) needs orbital angles that the collected catalog does not contain.
For the app this means the Hazard Predictor is a good **screening tool** (it rarely misses a
hazardous object, recall 0.85) but not a precise one (about 56 of every 100 asteroids it flags are
not flagged by NASA).

## 6. Limitations
1. No orbital angles, so MOID cannot be computed; `radial_gap_au` is only a rough stand-in. This
   limits all models near F1 0.6.
2. Partial crawl: 43,000 of about 63,000 catalog objects.
3. The label is NASA's classification rule, not a measured outcome and not an impact forecast.
4. Hyper-parameter and preprocessing trials used fast models and 3-fold cross-validation, so
   differences below about 0.005 F1 are noise.
5. Results can differ slightly with another scikit-learn version.
6. The app's 15 sample records are rounded demonstration values, not official data.
7. A JPL close-approach join was tested and rejected (leakage), see `docs/DATA_SOURCES.md`.

## 7. Possible future work
Collect orbital angles (ascending node, argument of perihelion) from JPL SBDB to compute MOID;
finish the catalog crawl; add probability calibration; predict from the app's own flyby fields.
