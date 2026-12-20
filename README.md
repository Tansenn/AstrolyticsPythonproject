# Astrolytics - Final-Term Project (CSC 4162 Programming in Python)

**Astrolytics Desktop** (mid-term: Tkinter app for near-Earth asteroid records) **extended with a
Data Science workflow**: data collection, cleaning, EDA, visualization, supervised and unsupervised machine
learning, and a trained model that runs inside the app.

> Educational tool. NOT a hazard warning system. The model imitates NASA's catalog classification
> "potentially hazardous"; it does not predict impacts.

## Run it
```
python -m pip install -r requirements.txt
python main.py
```
`main.py` is the single entry point. It first runs the **ML pipeline** (pictures pop up one by one and are saved in
`figures/`), then opens the **desktop app**. Windows: double-click `setup.bat`.
On Linux, Tkinter may need `sudo apt install python3-tk`.

| Command | What it does |
|---|---|
| `python main.py` | Quick pipeline (about 1 min + closing pictures), then the app |
| `python main.py --full` | Also trains and compares all 5 models (about 4 more minutes) |
| `python main.py --everything` | + 33 preprocessing trials + orbit-only experiment (10-20 minutes) |
| `python main.py --no-show` | Do not pop up pictures, only save them |
| `python main.py --skip-ml` | Open the app straight away (or double-click `start_app_only.bat`) |

In the app click **ML INSIGHTS: HAZARD PREDICTOR**: select a row and press *Use selected asteroid*, or type an
orbit yourself. Other tabs: Model Comparison, Data Insights, About & Limits.

## Structure
```
main.py            ONE entry point (ML pipeline, then app)
app/               desktop application: gui, manager, asteroid, validation, analysis, nasa_api, ml_service, ml_window
ml/                data science pipeline: cleaning, EDA, preprocessing trials, 5 models, comparison, clusters, final model
data/              raw catalog, processed dataset, demo records
models/            trained model (hazard_model.joblib) + model_card.json
figures/           every picture produced by the pipeline
tools/             NASA/JPL data collection scripts
docs/              PROJECT_GUIDE.md, PROJECT_SUMMARY.md, PROBLEM_DEFINITION.md, DATA_SOURCES.md, FINDINGS.md, APP_USER_GUIDE.txt
```

## Read these
| File | For |
|---|---|
| `docs/PROJECT_SUMMARY.md` | One-page summary, key numbers, suggested split between team members |
| `docs/PROJECT_GUIDE.md` | Full breakdown: what each part does, the dataset, the model, glossary, likely questions |
| `docs/FINDINGS.md` | Results, interpretation, limitations |
| `ml/ML_README.md`, `ml/PROCESS_EXPLAINED.md`, `ml/VIVA_NOTES.md` | The team's detailed ML notes |

## Headline results (test set, 8,565 asteroids, 6.4% hazardous)
| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| **Random Forest (used in the app)** | 0.442 | 0.851 | **0.582** | 0.969 |
| KNN | 0.679 | 0.471 | 0.556 | 0.954 |
| Gradient Boosting | 0.384 | 0.966 | 0.550 | 0.967 |
| Logistic Regression | 0.378 | 0.978 | 0.545 | 0.959 |
| Decision Tree | 0.431 | 0.730 | 0.542 | 0.839 |

## Requirement checklist (from the project PDF)
| Requirement / criterion (marks) | Where |
|---|---|
| Problem definition and extension (4) | `docs/PROBLEM_DEFINITION.md`, ML Insights window |
| Data collection and understanding (5) | `docs/DATA_SOURCES.md`, `tools/ml_dataset_import.py`, `ml/results/eda/data_understanding.txt` |
| Cleaning and preparation (5) | `ml/common.py`, `ml/features.py`, `ml/00_data_cleaning_eda.py`, `data/processed/` |
| EDA and visualization (8) | `ml/00_*.py`, `ml/00c_eda_seaborn.py`, `figures/eda/`, Data Insights tab |
| Analysis / modeling and evaluation (8) | `ml/00b` to `ml/08`, `ml/results/`, Model Comparison tab |
| Findings and interpretation (4) | `docs/FINDINGS.md`, About & Limits tab |
| Report and code quality (3) | this README, `requirements.txt`, commented code, fixed random seed (42) |
| Presentation and demonstration (3) | `docs/PROJECT_SUMMARY.md`, live demo via `python main.py` |

The 7-page PDF report is a separate submission item and is not part of this folder.
