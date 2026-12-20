# Astrolytics ML - Hazardous Asteroid Classification

> **Part of the merged final-term project.** This folder is the `ml/` package of the Astrolytics desktop app.
> The data now lives one level up: `../data/ml_asteroid_catalog.csv`. Install packages with `pip install -r ../requirements.txt`.
> Added in the merge: `features.py` (feature code shared with the app), `00c_eda_seaborn.py` (Seaborn EDA + processed dataset),
> `07_train_final_model.py` (saves the model the app loads), `08_orbit_clusters.py` (unsupervised K-Means).

**Task:** predict NASA's `is_potentially_hazardous` flag from an asteroid's orbit and brightness.
**Data:** `data/ml_asteroid_catalog.csv` (NASA NeoWs catalog, 43,000 asteroids, 42,821 after cleaning).
**Models (5):** Logistic Regression (base), Decision Tree, Random Forest, Gradient Boosting, KNN.
**Main metric:** F1 of the hazardous class (only 6.4% are hazardous, so accuracy misleads).
**Instructor requirement:** preprocessing trial and error -> `00b_preprocessing_experiments.py` (33 trials).

## Start here
0. `../README.md` - the whole merged project
1. `PROCESS_EXPLAINED.md` - the whole process in plain words
2. `VIVA_NOTES.md` - likely questions and answers
3. Your own model file (each starts with its own viva notes)

## Folder layout

| File | What it does |
|---|---|
| `common.py` | Shared cleaning, feature building, 80/20 split, scoring, saving, pop-up pictures |
| `00_data_cleaning_eda.py` | Data quality report, what we cleaned and why, overview picture |
| `00b_preprocessing_experiments.py` | **Trial and error** on preprocessing. Writes `preprocessing_config.json` |
| `preprocessing_config.json` | The winning preprocessing. Every model file reads it |
| `01_logistic_regression.py` | **Base model** |
| `02_decision_tree.py` | Decision Tree + tree diagram |
| `03_random_forest.py` | Random Forest |
| `04_gradient_boosting.py` | Gradient Boosting (HistGradientBoosting) |
| `05_knn.py` | K-Nearest Neighbors |
| `06_compare_models.py` | Comparison table, charts, before/after table |
| `features.py` | Feature formulas shared by the ML scripts and the desktop app (no matplotlib) |
| `00c_eda_seaborn.py` | Seaborn EDA, data-understanding report, writes `../data/processed/` |
| `07_train_final_model.py` | Trains + saves the Random Forest used by the app (`../models/`) |
| `08_orbit_clusters.py` | Unsupervised K-Means orbit clusters |
| `09_show_saved_results.py` | Copies all pictures to `../figures/`, shows the saved model comparison |
| `../main.py` | **Replaces the old run_all.py**: runs these scripts in order, then opens the app |
| `baseline_v1/` | Scores of the first version (before the experiments), used for the before/after table |
| `results/` | Outputs already generated |

## How to run
```
pip install -r ../requirements.txt
python ../main.py                  # quick pipeline (about 1 min) then the app; pictures pop up and are saved in ../figures/
python ../main.py --full           # also trains and compares all 5 models (about 4 more minutes)
python ../main.py --everything     # + the 33 preprocessing trials + orbit-only experiment (10-20 minutes)
python ../main.py --no-show        # only save pictures; add --skip-ml to open just the app
```
One model at a time (add `--show` to see its pictures, `--no-h` for the orbit-only experiment):
```
python 03_random_forest.py --show
python 03_random_forest.py --no-h
python 06_compare_models.py
```

## Results (test set, 8,565 asteroids, orbit + H)

| Model | Accuracy | Precision | Recall | **F1** | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Random Forest | 0.921 | 0.442 | 0.851 | **0.582** | 0.969 | 0.682 |
| KNN | 0.952 | 0.679 | 0.471 | 0.556 | 0.954 | 0.680 |
| Gradient Boosting | 0.898 | 0.384 | 0.966 | 0.550 | 0.967 | 0.649 |
| Logistic Regression (base) | 0.895 | 0.378 | 0.978 | 0.545 | 0.959 | 0.579 |
| Decision Tree | 0.921 | 0.431 | 0.730 | 0.542 | 0.839 | 0.432 |

Before vs after the preprocessing experiments (test F1): LR 0.401 -> 0.545, KNN 0.517 -> 0.556,
GB 0.544 -> 0.550, DT 0.551 -> 0.542, RF 0.604 -> 0.582. Average 0.523 -> 0.555.
Preprocessing helped simple models a lot and tree models not at all. Details in `PROCESS_EXPLAINED.md`.

Orbit only (without H): all models about 0.22-0.25 F1.
Your numbers may differ slightly on another scikit-learn version.

## Honest limitations (say these in the viva)
- The CSV has no orbital angles, so the Earth-orbit-intersection distance (MOID) behind NASA's label cannot be
  computed. `radial_gap_au` is only a rough stand-in. This caps every model near F1 0.6.
- The crawl is partial (43,000 of about 63,000 catalog objects).
- The hazard flag is NASA's classification, not a prediction of an actual impact.
- Trial results come from fast model versions and 3-fold CV, so differences under about 0.005 are noise.
- A JPL close-approach join was tested and rejected: F1 0.97, but only because being in that table already implies the
  distance condition of the label (leakage).
