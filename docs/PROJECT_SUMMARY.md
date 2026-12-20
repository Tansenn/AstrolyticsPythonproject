# Astrolytics: Project Summary

*(One-page summary for the team: Asef, Tansen, Jubaer. Full detail is in `PROJECT_GUIDE.md`.)*

## In one paragraph
Astrolytics Desktop (our mid-term app) stores and analyses near-Earth asteroid records. For the final term we
extended it with a complete Data Science workflow: we collected a **NASA catalog of 43,000 asteroids**, cleaned and
explored it, and trained **five machine learning models** to predict NASA's *"potentially hazardous"* label from an
asteroid's **orbit and size**. The best model, a **Random Forest (F1 0.58, recall 0.85, ROC-AUC 0.97)**, is built into
the app as a **Hazard Predictor**. Running `python main.py` first runs the ML pipeline (pictures pop up and are saved
in `figures/`), then opens the app.

## Problem
Mid-term app knew only one flyby per asteroid (size, speed, miss distance). NASA's hazardous label depends on the
**orbit and size**. *Can that label be predicted from orbit and size, and what matters most?*

## Data
NASA NeoWs catalog, 43,000 asteroids (partial crawl of about 63,000), 14 columns. Target: `is_potentially_hazardous`
(only **6.4%** are hazardous: imbalanced). Cleaned to **42,821** rows (168 placeholder values H = 99.99 and 11 missing H removed).

## Method
1. **Clean** the data and build features (perihelion, radial gap to Earth's orbit, size rule H <= 22).
2. **EDA** with Matplotlib and Seaborn (distributions, orbit groups, correlation).
3. **Preprocessing trial and error**: 33 trials (scaling, features, imbalance handling).
4. **Five models**: Logistic Regression (base), Decision Tree, Random Forest, Gradient Boosting, KNN.
   80/20 stratified split, GridSearchCV with 5-fold cross-validation, scored on 8,565 unseen asteroids.
5. **Unsupervised**: K-Means on orbit shape (3 clusters).
6. **Integration**: the Random Forest is saved and loaded by the app.

## Key results
| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| **Random Forest** | 0.44 | 0.85 | **0.58** | 0.97 |
| KNN | 0.68 | 0.47 | 0.56 | 0.95 |
| Gradient Boosting | 0.38 | 0.97 | 0.55 | 0.97 |
| Logistic Regression | 0.38 | 0.98 | 0.55 | 0.96 |
| Decision Tree | 0.43 | 0.73 | 0.54 | 0.84 |

## Key insights
- **Size (H) is the most important feature.** Without it every model falls from about 0.55 to about 0.22-0.25 F1.
- Apollo asteroids are flagged most often (9.7%); Amor orbits least (1.2%).
- Preprocessing helped simple models a lot (Logistic Regression 0.40 to 0.55) and tree models not at all.
- The model is a good *screening* tool (finds 85% of hazardous objects) but not a precise one (44% precision).
- Natural orbit clusters (K-Means) do not match the textbook Atira/Aten/Apollo/Amor groups.

## Limitations
No orbital angles in the data, so NASA's real MOID cannot be computed (scores stall near 0.6); partial catalog;
the label is a rule, not an impact forecast; this is an educational tool, not a warning system.

## The app (what to demonstrate)
Records, watchlist, map and charts from the mid-term, plus **ML INSIGHTS**: Hazard Predictor (select an asteroid or
type an orbit), Model Comparison, Data Insights, About & Limits.

## Suggested split of who explains what (the team can change it)
| Person | Topic | Where to look |
|---|---|---|
| **Asef** | Problem, dataset, cleaning, features, preprocessing experiments, Logistic Regression | `ml/00*.py`, `ml/01_*.py`, `ml/common.py`, `docs/DATA_SOURCES.md` |
| **Tansen** | EDA pictures, Decision Tree and Random Forest, model comparison and results | `ml/00c_*.py`, `ml/02_*.py`, `ml/03_*.py`, `ml/06_*.py` |
| **Jubaer** | Gradient Boosting, KNN, clusters, integration into the app and the live demo | `ml/04_*.py`, `ml/05_*.py`, `ml/08_*.py`, `app/ml_*.py` |

## Presentation checklist (from the project PDF)
Original application and its extension; problem and objectives; dataset and processing workflow; exploratory analysis
and visualizations; analytical techniques and model; key findings and conclusions; live demonstration.
All three members must be able to answer questions on any part, so everyone should read `PROJECT_GUIDE.md`
(especially sections 7 to 9 and 14).

## Numbers to remember
43,000 raw rows, 42,821 clean, 6.4% hazardous, 34,256 train / 8,565 test, 6 features, 5 models, 33 preprocessing
trials, best F1 0.582 (Random Forest), 3 clusters, 4 tabs in the ML window.
