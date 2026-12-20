# What is going on in this project (plain words)

## The goal in one sentence
NASA's catalog says, for each asteroid, "potentially hazardous: yes/no".
We give a model the asteroid's **orbit and brightness** and ask it to **guess that yes/no**.
Then we compare 5 different models to see which guesses best.
This is *classification*: the answer is one of two classes (0 = not hazardous, 1 = hazardous).

---

## Does the project satisfy the instructor's requirement?

> "Experiment with different preprocessing techniques through trial and error to improve model performance."

**The first version did not.** It had sensible preprocessing (drop broken rows, log transform, drop duplicate
columns) but those were decisions we made once, with one quick aphelion test. There was no systematic trial and error.

**This version does.** `00b_preprocessing_experiments.py` runs **33 trials in 5 stages**, scores each one with
cross-validation on the training data, keeps what helps, rejects what does not, and logs everything.

| Stage | What we tried | Winner | Evidence (mean F1 in CV) |
|---|---|---|---|
| 1. Scaling (LR, KNN) | none, standard, minmax, robust, quantile, power | **PowerTransformer** | none 0.394, standard 0.436, power 0.456 |
| 2. Orbit-size column | raw, log, clipped + log | log kept (all three tied) | 0.5076 / 0.5071 / 0.5074, so no real difference |
| 3. New features (forward selection) | aphelion, radial_gap, earth_crossing, h_le_22 | **h_le_22**, then **radial_gap_au** | 0.507 -> 0.528 -> 0.540 |
| 4. Remove features | drop each one in turn | **eccentricity dropped** (redundant) | 0.5403 -> 0.5410 (and fewer columns) |
| 5. Class imbalance | nothing, class weights, oversample, undersample | **class weights** | none 0.515, weights 0.541 |

Also tested and deliberately **not allowed** (shown in red in the chart): `data_arc_days` (a telescope property,
not an orbit property) and `is_sentry_object` (a NASA risk flag produced by the same analysis as the label).

### Did performance improve? (honest answer)
Test-set F1, before the experiments -> after:

| Model | Before | After | Change |
|---|---|---|---|
| Logistic Regression (base) | 0.401 | 0.545 | **+0.144** |
| KNN | 0.517 | 0.556 | **+0.039** |
| Gradient Boosting | 0.544 | 0.550 | +0.006 |
| Decision Tree | 0.551 | 0.542 | -0.009 |
| Random Forest | 0.604 | 0.582 | -0.022 |
| **Average of 5 models** | **0.523** | **0.555** | **+0.032** |

What this tells us (good viva material):
- Preprocessing helped **most for simple models** (LR, KNN). A linear model cannot invent the rule
  "H <= 22 and the orbit overlaps Earth's", so we handed it that rule as two features.
- **Tree models gained nothing**, because trees discover such thresholds by themselves. The small drops for the
  Decision Tree and Random Forest are within the normal wobble of a single train/test split, but we report them anyway.
- The gap between the base model and the best model shrank from 0.20 to 0.04. Good preprocessing did the
  job that a more complex model otherwise has to do.

---

## The whole pipeline

```
ml_asteroid_catalog.csv  (43,000 rows)
        |
        v
 1. CLEAN             remove broken rows                    -> 42,821 rows      common.py: clean_data
        |
        v
 2. BUILD CANDIDATE   perihelion, aphelion, log, radial_gap, h_le_22 ...        common.py: clean_data
    COLUMNS
        |
        v
 3. SPLIT             80% train / 20% test                  -> 34,256 / 8,565   common.py: load_split
        |
        v
 4. PREPROCESSING EXPERIMENTS (train data only, cross-validation)               00b_preprocessing_experiments.py
    trial and error -> writes preprocessing_config.json
    (which columns, which scaler, how to treat imbalance)
        |
        +---------------------------------------------+
        v                                             v
 5. TRAIN each model on train rows            6. TEST on the 8,565 unseen test rows
    GridSearchCV tunes its settings              predictions vs real answers
        |                                             |
        +----------------------+----------------------+
                               v
 7. SCORE  accuracy, precision, recall, F1, ROC-AUC, PR-AUC                     common.py: evaluate_and_save
                               v
 8. SAVE   results/with_H/<model>.json + pictures
                               v
 9. COMPARE all 5 models + before/after table                                   06_compare_models.py
```
The test rows are never used in steps 1-5. Every choice is made on the train data, then the test set is used once.

---

## What happens to the CSV, in detail

**The CSV** (`data/ml_asteroid_catalog.csv`): one row per asteroid, 14 columns: IDs and names (labels),
`absolute_magnitude_h`, two diameters, orbit columns (`eccentricity`, `semi_major_axis_au`, `inclination_deg`,
`orbital_period_days`, `data_arc_days`), `is_sentry_object`, and the answer **`is_potentially_hazardous`**.

**Cleaning (`clean_data`)**
- 168 rows have H = 99.99, NASA's placeholder for "unknown". Removed.
- 11 rows have no H. Removed.
- 43,000 -> **42,821** rows. No duplicates found.

**Columns we never give the models**
- `neo_reference_id`, `designation`, `name`, `name_limited`: just labels.
- `diameter_min_km`, `diameter_max_km`: a formula applied to H (correlation 1.00), the same information twice.
- `orbital_period_days`: nearly a copy of the semi-major axis (correlation 0.99, Kepler's third law).
- `is_sentry_object`, `data_arc_days`: tested in stage 3, not allowed (reasons above).

**Columns we build** (all created in `clean_data`; stage 3 and 4 decide which are used)

| Column | Meaning |
|---|---|
| `perihelion_au` | a(1-e), closest the asteroid gets to the Sun |
| `aphelion_au`, `log_aphelion_au` | a(1+e), farthest from the Sun |
| `log_semi_major_axis` | log of the orbit size, tames values up to 2,946 AU |
| `radial_gap_au` | gap between the asteroid's orbit and Earth's orbit (0.983 to 1.017 AU). 0 means the orbits overlap. A cheap stand-in for NASA's MOID |
| `earth_crossing` | 1 if radial_gap is 0 |
| `h_le_22` | 1 if H <= 22, NASA's size rule |

**Final features used by all models** (from `preprocessing_config.json`):
`inclination_deg`, `perihelion_au`, `log_semi_major_axis`, `absolute_magnitude_h`, `h_le_22`, `radial_gap_au`.

Example, asteroid 100085 (1992 UY4):

| Raw CSV | Model input |
|---|---|
| inclination 2.639582 | `inclination_deg` = 2.6396 |
| a = 2.651727, e = 0.618649 | `perihelion_au` = 2.651727 x (1 - 0.618649) = 1.0112 |
| a = 2.651727 | `log_semi_major_axis` = log(1 + 2.6517) = 1.2952 |
| H = 17.89 | `absolute_magnitude_h` = 17.89, `h_le_22` = 1 (since 17.89 <= 22) |
| perihelion 1.0112 is inside Earth's band | `radial_gap_au` = 0 |
| is_potentially_hazardous = 1 | answer y = 1 |
(Logistic Regression and KNN then pass these through the PowerTransformer.)

**Split:** 80% train (34,256) / 20% test (8,565), `stratify=y` so both have 6.44% hazardous,
`random_state=42` so every model sees the identical split.

**Class imbalance:** only 6.4% hazardous. "Always say no" would score 93.6% accuracy and be useless, so our
headline score is the **F1 of the hazardous class**, and the models use class weights.

**Training and tuning:** *training* = the model learns from the 34,256 train rows. *Hyper-parameters* are
settings picked before training (tree depth, number of neighbours...). **GridSearchCV** tries every combination
with 5-fold cross-validation on the train set only and keeps the best by F1. LR is the base model: not tuned.

**Scoring terms**

| Term | Meaning |
|---|---|
| TP / FP / FN / TN | true hazardous / false alarm / missed hazardous / true not hazardous |
| Precision | of everything flagged, how much was right = TP / (TP + FP) |
| Recall | of all real hazardous ones, how many we found = TP / (TP + FN) |
| **F1** | balance of precision and recall: our main score |
| ROC-AUC, PR-AUC | how well the model ranks asteroids by risk, whatever the cut-off |

---

## Two experiments
- **with_H** (main): the six features above.
- **orbit_only** (`--no-h`): the same minus `absolute_magnitude_h` and `h_le_22`.
  Every model falls to F1 of about 0.22-0.25. The hazard definition needs H <= 22, and our columns cannot rebuild
  the second condition (the true minimum distance between orbits needs orbital angles that are not in the CSV).

---

## Pictures: how to make them pop up

By default `python main.py` (project root) **saves and shows** each picture of the main experiment, one after another.
The script pauses on each picture: close the window to continue (or press Enter if your Python has no
window support, in which case the picture opens in your normal image viewer).

```
python main.py                     # pictures pop up one by one, saved in figures/
python main.py --no-show           # only save them (results/ and figures/)
python main.py --full              # adds the 5 models; --everything adds the 33 trials (slow)
python 03_random_forest.py --show  # one model on its own
```
The pictures are always saved to `results/` whether or not they pop up.

---

## Who does what

| Person | Files | Topic |
|---|---|---|
| **Asef** | `01_logistic_regression.py`, `common.py`, `00_data_cleaning_eda.py`, `00b_preprocessing_experiments.py` | Base model, cleaning, features, the trial-and-error experiments |
| **Tansen** | `02_decision_tree.py`, `03_random_forest.py` | Single tree to forest (bagging) |
| **Jubu** | `04_gradient_boosting.py`, `05_knn.py` | Boosting, and distance-based KNN |

`06_compare_models.py` is shared. Everyone should understand this whole document.
