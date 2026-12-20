# Astrolytics: Full Project Guide

Read this first. It explains **what the whole project does, how the pieces fit, what every term means,
and what the machine learning model does with the dataset**. It is written so that all three team
members (Asef, Tansen, Jubaer) can explain any part of it to faculty.

Contents
1. The project in one minute
2. What happens when you run `python main.py`
3. Folder map
4. The dataset
5. Data cleaning and features
6. Exploratory data analysis (what the pictures show)
7. The machine learning, step by step
8. The five models in plain words
9. Results and how to read them
10. How the model is used inside the app
11. Unsupervised learning (clusters)
12. Glossary of terms
13. Limitations (say these yourself before faculty ask)
14. Questions faculty may ask, with short answers

---

## 1. The project in one minute

**Mid-term project: Astrolytics Desktop.** A Tkinter app where a student or teacher keeps near-Earth
asteroid records (name, diameter, speed, miss distance, approach date), searches them, keeps a
watchlist, sees summary statistics, "unusual" asteroids, charts, an animated solar-system map, and
can fetch the next 7 days of close approaches from NASA. Data is stored in a local SQLite database.

**Final-term extension: a Data Science workflow.** NASA labels every asteroid in its catalog as
*potentially hazardous* (yes/no). We took a catalog of **43,000 asteroids**, cleaned it, explored it,
and trained **five machine learning models** to *predict NASA's yes/no label from the asteroid's orbit
and size*. The best model (Random Forest) is saved and **built into the app**: select an asteroid
(or type an orbit) and the app tells you whether the model thinks NASA would call it hazardous.

**Why this is a real extension and not a new project:** the mid-term app only knew about *one flyby*
(size, speed, miss distance). NASA's hazardous label depends on the asteroid's *orbit and size*, which the
app did not use. Now it does.

**Important honesty:** the model imitates NASA's *classification rule*. It does **not** predict whether an
asteroid will hit Earth. The whole thing is an educational tool.

---

## 2. What happens when you run `python main.py`

`main.py` is the one entry point. It does two parts, in this order.

**PART 1: the ML pipeline** (runs scripts from the `ml/` folder one after another; each picture pops up,
you close it, the next one appears; every picture is also saved in `figures/`).

| Step | Script | What it does | Time |
|---|---|---|---|
| 1 | `00_data_cleaning_eda.py` | Loads the raw CSV, reports problems (missing values, placeholders, duplicates), cleans, shows the first overview picture | seconds |
| 2 | `00c_eda_seaborn.py` | Deeper EDA with Seaborn: distributions, orbit groups, correlation heatmap. Saves the processed dataset | seconds |
| 3 | `08_orbit_clusters.py` | Unsupervised K-Means: do asteroids form natural orbit groups? | seconds |
| 4 | `07_train_final_model.py` | Trains the Random Forest and saves it to `models/` for the app | about 10 s |
| 5 | `09_show_saved_results.py` | Copies every picture to `figures/` and shows the saved model comparison | seconds |

**PART 2: the app.** The Astrolytics window opens. Click **ML INSIGHTS: HAZARD PREDICTOR** to use the model.

Other ways to run it:

| Command | What it does |
|---|---|
| `python main.py` | Quick pipeline (about 1 minute plus the time to close the pictures), then the app |
| `python main.py --full` | Also trains and compares all 5 models (about 4 more minutes) |
| `python main.py --everything` | Full + the 33 preprocessing trials + the "without H" experiment (10 to 20 minutes) |
| `python main.py --no-show` | Do not pop up pictures, only save them |
| `python main.py --skip-ml` | Open the app straight away |

Why the quick mode does not retrain all five models: it takes minutes. For the presentation use the
quick mode, and show the model comparison from the saved results (step 5), or run `--full` once before
the presentation starts.

---

## 3. Folder map

```
main.py                 ONE entry point: ML pipeline, then the app
requirements.txt        packages to install
README.md               short overview and run instructions
setup.bat               Windows: install packages, then run main.py
start_app_only.bat      Windows: open the app without the ML part

app/                    the desktop application
  gui.py                  the Tkinter window (map, table, form, buttons, charts)
  manager.py              AsteroidManager: add, search, update, delete, watchlist, SQLite
  asteroid.py             Asteroid class (one record)
  validation.py           checks what the user types
  analysis.py             NumPy statistics, unusual asteroids, size categories
  nasa_api.py             NASA NeoWs client (next 7 days)
  ml_service.py           loads the trained model, predicts, looks asteroids up in the catalog
  ml_window.py            the "ML Insights" window (4 tabs)

ml/                     the data science pipeline
  common.py               shared cleaning, train/test split, scoring, saving pictures
  features.py             feature formulas shared with the app
  00_data_cleaning_eda.py, 00c_eda_seaborn.py      understanding, cleaning, EDA
  00b_preprocessing_experiments.py                 33 trial-and-error preprocessing tests
  01_logistic_regression.py ... 05_knn.py          the five models
  06_compare_models.py                             comparison of the five
  07_train_final_model.py                          the model for the app
  08_orbit_clusters.py                             unsupervised learning
  09_show_saved_results.py                         copy and show saved pictures
  results/                all tables, scores and pictures the scripts produce
  *.md                    older notes: PROCESS_EXPLAINED, VIVA_NOTES, ML_README

data/
  ml_asteroid_catalog.csv                  raw dataset (43,000 asteroids)
  processed/ml_asteroid_catalog_clean.csv  processed dataset (42,821 asteroids, extra columns)
  asteroids.json, watchlist.json           15 demo records for the app

models/                 hazard_model.joblib (trained model) + model_card.json (its scores and settings)
figures/                every picture, saved here (eda/, clusters/, with_H/, orbit_only/, preprocessing/)
tools/                  scripts that collect data from NASA/JPL (ml_dataset_import.py, data_collection.py)
docs/                   this guide, summary, problem definition, data sources, findings, app user guide
```

---

## 4. The dataset

| Item | Detail |
|---|---|
| Name | NASA NeoWs asteroid catalog |
| How we got it | `tools/ml_dataset_import.py` calls NASA's API page by page and saves the result |
| Size | 43,000 asteroids (about 63,000 exist, so this is a **partial** crawl) |
| One row | One asteroid |
| Answer column (target) | `is_potentially_hazardous`: 1 = NASA calls it hazardous, 0 = not |

The columns that matter:

| Column | Plain meaning |
|---|---|
| `absolute_magnitude_h` (H) | How bright the asteroid is. Smaller H = brighter = **bigger** asteroid |
| `semi_major_axis_au` | Average distance from the Sun, in AU (1 AU = Earth to Sun) |
| `eccentricity` | How stretched the orbit is. 0 = circle, close to 1 = very long oval |
| `inclination_deg` | How much the orbit is tilted compared with Earth's orbit |
| `orbital_period_days` | Time for one orbit (almost a copy of the semi-major axis) |
| `data_arc_days` | How long the asteroid has been observed |
| `is_sentry_object` | Another NASA risk flag (not used, see leakage) |
| `diameter_min_km`, `diameter_max_km` | Size, calculated from H (not used, duplicates H) |
| `neo_reference_id`, `designation`, `name` | Identifiers |

**What "potentially hazardous" means at NASA:** the asteroid's orbit can come within **0.05 AU
(about 7.5 million km)** of Earth's orbit (this distance is called the **MOID**) **and** it is big
enough (H of 22 or less, roughly 140 m or larger). So the label is a rule about orbit and size.

---

## 5. Data cleaning and features

**Cleaning** (`clean_data` in `ml/common.py`): 43,000 rows become **42,821**.
- 168 rows have H = 99.99. That is NASA's placeholder for "unknown", not a real measurement. Removed.
- 11 rows have no H at all. Removed.
- Duplicates: none found. Missing values in other columns (for example 416 in `data_arc_days`) are not used by the model.

**Columns we deliberately do not use**
- identifiers and names (just labels)
- `diameter_*` (the same information as H, correlation 1.0)
- `orbital_period_days` (correlation 0.99 with semi-major axis)
- `is_sentry_object` (produced by the same NASA analysis as the answer: **leakage**)
- `data_arc_days` (says how long it was watched, not what its orbit is: it would make the model "cheat" on observation history)

**Feature engineering** (`ml/features.py`): new columns calculated from the raw ones.

| New column | Formula or meaning |
|---|---|
| `perihelion_au` | a x (1 - e): closest point to the Sun |
| `aphelion_au` | a x (1 + e): farthest point from the Sun |
| `log_semi_major_axis` | log(1 + a): tames extreme orbits (up to 2,946 AU) |
| `radial_gap_au` | Gap between the asteroid's orbit and Earth's orbit band (0.983 to 1.017 AU). 0 = they overlap. A rough stand-in for MOID |
| `earth_crossing` | 1 if the gap is 0 |
| `h_le_22` | 1 if H <= 22 (NASA's size rule) |
| `neo_group` | Atira / Aten / Apollo / Amor (classic NEO families, see glossary) |

**The six features the models finally use:** `inclination_deg`, `perihelion_au`, `log_semi_major_axis`,
`absolute_magnitude_h`, `h_le_22`, `radial_gap_au`.

**Trial and error preprocessing** (`00b_preprocessing_experiments.py`, the instructor's requirement): 33 trials
in 5 stages tested scalers, orbit-size transforms, new features, removing features and imbalance handling.
Winners: **PowerTransformer** scaling, **log** of the orbit size, the features `h_le_22` and `radial_gap_au`,
dropping `eccentricity` (redundant), and **class weights** for imbalance. It helped simple models a lot
(Logistic Regression F1 0.401 to 0.545) and tree models not at all, because trees find thresholds by themselves.

---

## 6. Exploratory data analysis (what the pictures show)

| Picture (in `figures/eda/`) | What to say |
|---|---|
| `eda_overview.png` | Only 6.4% are hazardous (imbalanced). Hazardous asteroids have small H, i.e. are large |
| `eda_distributions.png` | H of hazardous objects sits almost entirely below 22. They have lower perihelion and higher eccentricity |
| `eda_neo_groups.png` | Share flagged hazardous: Apollo 9.7%, Aten 6.3%, Amor 1.2% (Amor orbits do not cross Earth's). Atira shows 21% but has only 42 objects |
| `eda_orbit_scatter.png` | Orbit shape (semi-major axis against eccentricity) coloured by the label |
| `eda_correlation.png` | H has the strongest link with the label (-0.31). `data_arc_days` correlates too (0.29), but only because big objects are watched longer, so we leave it out |

---

## 7. The machine learning, step by step

**The task.** *Binary classification*: for each asteroid predict class 1 (hazardous) or class 0 (not).
It is **supervised learning** because the correct answers (NASA's labels) are known and the model learns from them.

```
raw CSV (43,000)
   -> clean (42,821)
   -> build features (6 columns used)
   -> split 80% train (34,256) / 20% test (8,565), same split for every model, random seed 42
   -> preprocessing experiments (on train data only)
   -> train each model on the train rows (GridSearchCV tunes the settings, 5-fold cross-validation)
   -> test on the 8,565 asteroids the model has never seen
   -> score: precision, recall, F1, ROC-AUC ...
   -> compare the 5 models, keep the best (Random Forest) and save it
```

**Why a test set?** A model can memorise its training data. Only data it has never seen tells us how it
will behave on new asteroids.

**Why `stratify`?** Hazardous asteroids are rare. Stratifying keeps 6.4% hazardous in both train and test.

**Why not accuracy?** 93.6% of asteroids are not hazardous, so a useless model that always answers "not
hazardous" would already be 93.6% accurate. We judge models by the **F1 score of the hazardous class**.

**Example of one row going through the model** (asteroid 100085, "1992 UY4"):

| Raw columns | Becomes |
|---|---|
| a = 2.6517 AU, e = 0.6186 | perihelion = 2.6517 x (1 - 0.6186) = 1.011 AU, inside Earth's band, so `radial_gap_au` = 0 |
| H = 17.89 | `absolute_magnitude_h` = 17.89 and `h_le_22` = 1 |
| inclination = 2.64 degrees | `inclination_deg` = 2.64 |
| NASA's label | 1 (hazardous), the model should answer 1 as well |

---

## 8. The five models in plain words

| Model | Idea | Strength | Weakness |
|---|---|---|---|
| **Logistic Regression** (base) | Draws one straight boundary between the two classes using a weighted sum of the features | Simple, fast, easy to explain | Cannot learn rules like "H <= 22 AND orbit overlaps Earth's" by itself |
| **Decision Tree** | A flowchart of yes/no questions ("H <= 22?", "perihelion < 1?") | Very easy to read and draw | One tree overfits and is unstable |
| **Random Forest** | 200 different trees vote (each trained on a random sample of rows and features: **bagging**) | Strong on tabular data, little tuning | Harder to explain than one tree |
| **Gradient Boosting** | Trees built one after another, each fixing the errors of the previous ones: **boosting** | Often the most accurate | More settings, can overfit |
| **KNN** (K-Nearest Neighbours) | Looks at the 11 most similar asteroids and copies their majority answer | No training step, intuitive | Needs scaled features, slow on huge data |

---

## 9. Results and how to read them

Test set: 8,565 asteroids the models never saw (552 hazardous).

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| **Random Forest** | 0.442 | 0.851 | **0.582** | 0.969 |
| KNN | 0.679 | 0.471 | 0.556 | 0.954 |
| Gradient Boosting | 0.384 | 0.966 | 0.550 | 0.967 |
| Logistic Regression | 0.378 | 0.978 | 0.545 | 0.959 |
| Decision Tree | 0.431 | 0.730 | 0.542 | 0.839 |

How to read it:
- **Recall 0.85** means the Random Forest finds 85% of the hazardous asteroids (it misses 82 of 552).
- **Precision 0.44** means that of the asteroids it calls hazardous, only 44% really are; the rest are false alarms.
- Logistic Regression and Gradient Boosting find almost every hazardous asteroid (recall about 0.97) but raise
  many false alarms. KNN is the opposite: few false alarms, but it misses half. **Random Forest balances both
  and has the best F1**, so it is the model used in the app.
- **ROC-AUC 0.97** says the model ranks asteroids very well (a random hazardous one gets a higher score than a
  random non-hazardous one 97% of the time), even though the yes/no cut-off gives modest precision.

**What matters most to the model** (Random Forest feature importance): H 0.38, `h_le_22` 0.31, `radial_gap_au` 0.12,
`perihelion_au` 0.12, inclination 0.04, orbit size 0.03. **Size dominates.**

**Experiment without H** (`orbit_only`): every model falls from about 0.55 to about 0.22-0.25 F1. Orbit alone
cannot reproduce NASA's rule, because the rule has a size condition.

---

## 10. How the model is used inside the app

1. `main.py` part 1 trains the Random Forest and saves `models/hazard_model.joblib` (and `model_card.json` with
   its settings and scores). If the file is missing or made by another scikit-learn version, the app trains it again.
2. In the app, **ML INSIGHTS: HAZARD PREDICTOR** opens a window with four tabs:
   - **Hazard Predictor.** *Use selected asteroid*: the app finds the asteroid in the NASA catalog by its ID,
     fills in the four orbit numbers, builds the same six features as in training (`ml/features.py`) and asks
     the model. Or type semi-major axis, eccentricity, inclination and H yourself.
     The answer shows the probability of "hazardous", a probability bar, the orbit group, and (for catalog
     asteroids) what NASA says and whether the model agrees.
   - **Model Comparison.** Scores of the five models and with-H against orbit-only F1.
   - **Data Insights.** Live charts: class balance, size distribution, hazard rate per orbit group, feature importance.
   - **About & Limits.** What the model is, and what it is not.
3. Example: select *99942 Apophis*. Model says hazardous with 96% probability. NASA's flag is hazardous: agree.
   Select *433 Eros*: model says 0%, NASA's flag is not hazardous: agree.
   (Most catalog asteroids were part of the training data, so such demos look better than they would for a brand-new object. The app says so.)

---

## 11. Unsupervised learning (clusters)

`08_orbit_clusters.py` runs **K-Means** on orbit shape only (semi-major axis, eccentricity, inclination). It
never sees the hazard label. The best number of clusters by silhouette score is **3**. The clusters do **not**
match the textbook Atira/Aten/Apollo/Amor groups (adjusted Rand index 0.03), because those groups are defined
relative to Earth's orbit, while K-Means groups by overall orbit shape. The cluster of tilted, larger-orbit
asteroids has the highest hazardous share (8.9%), the compact low-tilt cluster the lowest (3.6%).

---

## 12. Glossary of terms

**Astronomy**

| Term | Meaning |
|---|---|
| Asteroid | A rocky body orbiting the Sun |
| NEO (Near-Earth Object) | An asteroid or comet whose orbit brings it near Earth's orbit |
| AU (astronomical unit) | Earth-Sun distance, about 150 million km |
| Semi-major axis (a) | Average distance of the orbit from the Sun |
| Eccentricity (e) | Shape of the orbit: 0 circle, near 1 very elongated |
| Inclination (i) | Tilt of the orbit against Earth's orbit plane |
| Perihelion (q) | Closest point to the Sun: q = a(1 - e) |
| Aphelion (Q) | Farthest point from the Sun: Q = a(1 + e) |
| Absolute magnitude (H) | Brightness at a standard distance; smaller H = bigger object. H 22 is about 140 m |
| MOID | Minimum Orbit Intersection Distance: closest distance between the asteroid's orbit and Earth's orbit |
| PHA (potentially hazardous asteroid) | MOID of 0.05 AU or less and H of 22 or less |
| Sentry | NASA's impact-monitoring system; `is_sentry_object` marks objects on its list |
| Apollo / Aten / Amor / Atira | NEO families by orbit. Apollo and Aten cross Earth's orbit; Amor approaches without crossing; Atira stay entirely inside Earth's orbit |
| JPL, NeoWs, CAD | NASA's Jet Propulsion Laboratory, its asteroid web service, and its close-approach data |

**Data science**

| Term | Meaning |
|---|---|
| Dataset, row, column | The table; one asteroid per row; one property per column |
| Target / label | The column to predict (`is_potentially_hazardous`) |
| Feature | A column given to the model as input |
| Data cleaning | Removing or fixing wrong, missing or duplicate data |
| Placeholder value | A fake number meaning "unknown" (H = 99.99) |
| Feature engineering | Creating new columns from existing ones |
| EDA | Exploratory data analysis: looking at distributions and relationships before modelling |
| Correlation | How strongly two columns move together (-1 to +1) |
| Outlier | A value far from the rest |
| Scaling / normalising | Putting features on comparable ranges (needed for Logistic Regression and KNN) |
| Log transform | Taking logarithms so extreme values do not dominate |
| Processed dataset | The cleaned table with the engineered columns |
| Data leakage | A feature that secretly contains the answer, which makes scores look great but useless |

**Machine learning**

| Term | Meaning |
|---|---|
| Supervised learning | Learning from examples with known answers |
| Unsupervised learning | Finding structure without answers (clustering) |
| Classification | Predicting a category (hazardous or not) |
| Train / test split | Learn on one part, judge on a part the model has not seen |
| Stratified split | Keeps the class proportions equal in both parts |
| Class imbalance | One class is much rarer (6.4% hazardous) |
| Class weights | Telling the model to treat mistakes on the rare class as more costly |
| Overfitting | Memorising the training data, so it fails on new data |
| Hyper-parameter | A setting chosen before training (tree depth, number of neighbours) |
| Cross-validation | Splitting the training data into folds and rotating which fold is used for checking |
| GridSearchCV | Tries every combination of hyper-parameters with cross-validation and keeps the best |
| Bagging / boosting | Many parallel trees that vote / trees built one after another that fix mistakes |
| Feature importance | How much each feature was used by the model |
| Confusion matrix | Table of true/false positives and negatives |
| TP / FP / FN / TN | Correctly flagged / false alarm / missed hazardous / correctly cleared |
| Accuracy | Share of all predictions that are right (misleading when classes are imbalanced) |
| Precision | Of those flagged hazardous, how many truly are: TP / (TP + FP) |
| Recall | Of all truly hazardous, how many were found: TP / (TP + FN) |
| F1 score | Balance of precision and recall (our main score) |
| ROC-AUC, PR-AUC | How well the model ranks cases, independent of the cut-off |
| Clustering, K-Means | Grouping similar rows; K-Means makes k groups around centres |
| Silhouette score | How well separated clusters are (higher is better) |
| Adjusted Rand index | Agreement between two groupings (1 = same, 0 = random) |

**Software**

| Term | Meaning |
|---|---|
| Tkinter | Python's built-in window toolkit (the app's interface) |
| SQLite | A small database stored in one file (`data/astrolytics.db`) |
| Pandas / NumPy | Libraries for tables and for numeric calculations |
| Matplotlib / Seaborn | Libraries for charts |
| scikit-learn | The machine learning library (models, scaling, scoring) |
| joblib | Saves a trained model to a file and loads it again |
| API | A web service the program can ask for data (NASA NeoWs) |

---

## 13. Limitations (say these yourself)

1. **No orbital angles** in the catalog, so NASA's real MOID cannot be computed. Our `radial_gap_au` is only a
   rough stand-in. This is why every model stops near F1 0.6.
2. **Partial data:** 43,000 of about 63,000 objects.
3. **The label is a classification rule**, not a measured outcome. The model does not predict impacts.
4. Precision is modest: about 56 of every 100 asteroids the model flags are not flagged by NASA. It is a screening tool.
5. Preprocessing trials used fast models and 3-fold cross-validation, so differences under about 0.005 F1 are noise.
6. Catalog asteroids shown in the demo were mostly in the training data.
7. The 15 records in `asteroids.json` are rounded demonstration values, not official NASA data.
8. We tested a JPL close-approach table as extra data. It scored F1 0.97, but only through leakage (being listed
   there already implies the distance condition), so we rejected it.

---

## 14. Questions faculty may ask, with short answers

**What is the problem you solve?** Predict NASA's "potentially hazardous" label from an asteroid's orbit and size,
and give the app a way to explain and imitate that label.

**How is it related to your mid-term project?** Same app. The mid-term app stored flyby records; the extension adds
a 43,000-asteroid dataset, an ML pipeline and a Hazard Predictor window inside the app.

**Where does the data come from?** NASA NeoWs catalog through NASA's API (`tools/ml_dataset_import.py`).

**What did you clean?** 168 placeholder values (H = 99.99) and 11 missing values; 43,000 to 42,821 rows. No duplicates.

**Why is accuracy not your main metric?** 93.6% of asteroids are not hazardous; always answering "no" gets 93.6%.
We use F1 of the hazardous class, with precision and recall.

**Why Random Forest?** Best F1 (0.582) and best balance of precision and recall; needs no scaling; handles the
"H <= 22 and orbit overlaps Earth's" rule naturally.

**Why does one model have recall 0.98 and another 0.47?** They place the yes/no cut-off differently: class-weighted
linear and boosting models lean toward flagging everything suspicious; KNN has no class weighting, so it is conservative.

**What is data leakage and did you have it?** A feature that secretly holds the answer. We found and rejected two
candidates (`is_sentry_object` and the JPL close-approach table) and excluded `data_arc_days`.

**Why do the scores stop near 0.6?** The real label uses MOID, which needs orbital angles missing from our data.

**How do you know it is not overfitting?** Scores are measured on 8,565 test asteroids never used in training or
tuning; tuning used cross-validation on the training part only.

**What does the unsupervised part add?** It shows that natural orbit clusters do not coincide with the classic NEO
families and links cluster type to hazard rate.

**Is this a hazard warning system?** No. It imitates a catalog classification and is for education.

**How can the project be reproduced?** `pip install -r requirements.txt`, then `python main.py --full`. The random
seed is fixed (42) so the numbers repeat.
