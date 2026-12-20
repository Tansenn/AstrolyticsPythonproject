# Viva notes

## Who does what
| Person | Models | Also owns |
|---|---|---|
| Asef | `01_logistic_regression.py` (base) | `common.py`, `00_data_cleaning_eda.py`, `00b_preprocessing_experiments.py` |
| Tansen | `02_decision_tree.py` + `03_random_forest.py` | Single tree -> forest |
| Jubu | `04_gradient_boosting.py` + `05_knn.py` | Boosting vs bagging, distance-based KNN |

Everyone should know the shared pipeline below, `PROCESS_EXPLAINED.md`, and the final comparison.

## The shared pipeline (anyone can be asked)
1. **Cleaning:** removed 168 rows with H = 99.99 (placeholder) and 11 with missing H -> 42,821 rows.
2. **Preprocessing experiments:** 33 trials over 5 stages (scaler, orbit-size transform, new features,
   removing features, imbalance handling), judged by 3-fold CV on the TRAIN data only. Winners are written to
   `preprocessing_config.json`, which every model file reads.
3. **Final features:** inclination, perihelion, log semi-major axis, H, `h_le_22`, `radial_gap_au`.
4. **Split:** 80/20 stratified, `random_state=42`. Each row is a different asteroid, so no group split is needed.
5. **Imbalance:** 6.4% hazardous, handled with class weights (KNN has none).
6. **Tuning:** GridSearchCV, 5-fold CV on the train set, scoring F1. The test set is used once at the end.
7. **Metric:** F1 of the hazardous class. Accuracy misleads: "always no" gets 93.6%.

## Final results (test set, orbit + H)
| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Random Forest | 0.442 | 0.851 | **0.582** | 0.969 |
| KNN | 0.679 | 0.471 | 0.556 | 0.954 |
| Gradient Boosting | 0.384 | 0.966 | 0.550 | 0.967 |
| Logistic Regression (base) | 0.378 | 0.978 | 0.545 | 0.959 |
| Decision Tree | 0.431 | 0.730 | 0.542 | 0.839 |

## Q&A about the preprocessing experiments
- **Did you do trial and error on preprocessing?** Yes, `00b_preprocessing_experiments.py`: 33 trials, all logged in
  `results/preprocessing/trial_log.csv`, chart in `preprocessing_trials.png`.
- **How do you avoid cheating?** Trials use cross-validation inside the TRAIN set only. The test set is touched once.
- **What helped most?** Two new features: `h_le_22` (NASA's size rule) and `radial_gap_au` (how far the asteroid's
  orbit stays from Earth's orbit). The best scaler for LR/KNN was PowerTransformer.
- **What did not help?** Log vs raw vs clipped orbit size (all tied), aphelion, `earth_crossing`, undersampling.
- **Why did trees not improve?** Trees learn thresholds like "H <= 22" and "gap = 0" by themselves. Linear and
  distance models cannot, so they gained +0.144 (LR) and +0.039 (KNN) F1.
- **Why did RF/DT go down a bit?** Differences of 0.01-0.02 are inside the noise of one split; we report it honestly.
- **Why not oversampling, which scored slightly higher in the trial?** Inside GridSearchCV, duplicated rows would
  land in both training and validation folds (leakage) unless you add the `imbalanced-learn` library. Gain was 0.007.
- **Why did you reject `data_arc_days` and `is_sentry_object`?** Arc length describes how long telescopes watched the
  object, not its orbit. The Sentry flag comes from the same impact analysis as the label. Both are in the trial
  log (red bars) so the decision is visible.
- **What is `radial_gap_au`?** Earth's orbit spans 0.983-1.017 AU from the Sun. If the asteroid's closest and
  farthest distances never reach that band, the gap is the distance to it. It is a cheap stand-in for NASA's MOID,
  which we cannot compute without orbital angles.

## Q&A per model

**Logistic Regression (base)**
- Weighted sum of features -> sigmoid -> probability.
- Why scale? Features have different ranges; the scaler sits inside a Pipeline and learns only from train data.
- Biggest weights: `h_le_22` (+2.67) pushes towards hazardous, `radial_gap_au` (-2.60) pushes away (a big gap
  means no overlap with Earth's orbit).
- It went from F1 0.40 to 0.545 purely through preprocessing.

**Decision Tree**
- Splits on the question that most reduces Gini impurity. Depth and leaf size are tuned by CV.
- Importance: H 0.67, `radial_gap_au` 0.21. `h_le_22` gets 0.00 because the tree already splits on H itself.

**Random Forest (best, F1 0.582)**
- 200 trees on bootstrap samples and random feature subsets, then vote (bagging). Averaging cancels single-tree errors.
- Importance: H 0.38, `h_le_22` 0.31, `radial_gap_au` 0.12, perihelion 0.12.

**Gradient Boosting**
- Trees built one after another, each fixing the previous errors (boosting). scikit-learn's HistGradientBoosting.
- Recall 0.97 but precision 0.38: it flags many asteroids. ROC-AUC 0.967 is as good as the forest's. A higher
  decision threshold would trade recall for precision.

**KNN**
- Finds the K = 11 most similar asteroids and lets them vote (closer ones count more).
- Scaling is mandatory because it uses distances. No class weights, so recall is only 0.47, but precision is the
  highest (0.68), the opposite profile to Gradient Boosting.

## Whole-project questions
- **Why does removing H crush every model (F1 about 0.23)?** The label needs H <= 22, and our columns cannot
  rebuild the other condition (MOID), so without H the models only see weak orbit hints.
- **Why not join the JPL close-approach file?** F1 jumps to 0.97, but only because being in that table already
  implies the distance condition of the label. That is leakage, not learning.
- **Is F1 0.58 good?** It is limited by the missing orbit angles, not by a bug. ROC-AUC 0.97 shows the ranking is strong.
- **Could we do better?** Add the missing orbital elements or MOID, tune the decision threshold, try XGBoost.
