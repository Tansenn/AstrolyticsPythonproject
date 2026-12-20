"""
common.py  -  shared code used by ALL five model files.

Why one shared file?
    Every model must be trained and tested on EXACTLY the same cleaned data
    and the same train/test split. Otherwise the comparison is not fair.
    So the cleaning, splitting and scoring live here, and each model file
    only contains what is different about that model.

What is inside:
    1. clean_data()           - cleaning + feature engineering
    2. load_split()           - 80/20 stratified train/test split
    3. evaluate_and_save()    - scores a trained model and saves the results
    4. save_feature_importance() - bar chart for tree based models
"""

import argparse
import json
import os
import sys

import matplotlib

# --show  -> pictures also OPEN in a window, one at a time (script pauses
#            until you close the window).
# default -> pictures are only SAVED to the results folder ("Agg" backend =
#            no windows). main.py passes --show unless you use --no-show.
SHOW_PLOTS = "--show" in sys.argv
if not SHOW_PLOTS:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from features import H_DERIVED, add_orbit_features  # shared with the desktop app

# ----------------------------------------------------------------------------
# Settings (change them here and every model changes together)
# ----------------------------------------------------------------------------
BASE_FOLDER = os.path.dirname(os.path.abspath(__file__))
PROJECT_FOLDER = os.path.dirname(BASE_FOLDER)          # one level up = the whole project
DATA_FILE = os.path.join(PROJECT_FOLDER, "data", "ml_asteroid_catalog.csv")
RESULTS_FOLDER = os.path.join(BASE_FOLDER, "results")
FIGURES_FOLDER = os.path.join(PROJECT_FOLDER, "figures")   # every picture is also copied here

TARGET = "is_potentially_hazardous"   # 1 = hazardous, 0 = not hazardous
RANDOM_STATE = 42                      # same random numbers every run
TEST_SIZE = 0.20                       # 80% train, 20% test

# ---------------------------------------------------------------------------
# PREPROCESSING CONFIG
# Which columns the models see, which scaler LR/KNN use, how imbalance is handled.
# The first version of our project used BASELINE_CONFIG.  The script
# 00b_preprocessing_experiments.py tries many alternatives and writes the winner
# to preprocessing_config.json. If that file exists, ALL models use it.
# ---------------------------------------------------------------------------
BASELINE_CONFIG = {
    "features": ["eccentricity", "inclination_deg", "perihelion_au",
                 "log_semi_major_axis", "absolute_magnitude_h"],
    "scaler": "standard",
    "imbalance": "class_weight",
}
CONFIG_FILE = os.path.join(BASE_FOLDER, "preprocessing_config.json")

# H_DERIVED (columns computed from H) comes from features.py


def load_config():
    """Tuned config if the experiment script has been run, else the baseline."""
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE) as file:
            return json.load(file)
    return dict(BASELINE_CONFIG)


def class_weight_setting():
    """'balanced' or None, as chosen by the imbalance experiment."""
    return "balanced" if load_config()["imbalance"] == "class_weight" else None


def make_scaler(name=None):
    """Build the scaler chosen by the experiments (used by LR and KNN only)."""
    from sklearn.preprocessing import (FunctionTransformer, MinMaxScaler,
                                       PowerTransformer, QuantileTransformer,
                                       RobustScaler, StandardScaler)
    name = name or load_config()["scaler"]
    return {
        "none": FunctionTransformer(),            # does nothing
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
        "robust": RobustScaler(),
        "quantile": QuantileTransformer(output_distribution="normal",
                                        n_quantiles=1000, random_state=42),
        "power": PowerTransformer(),
    }[name]


# ----------------------------------------------------------------------------
# 1. Command line option
# ----------------------------------------------------------------------------
def get_args():
    """Every model file accepts:   --no-h   (run without the size feature H)."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--no-h", action="store_true",
        help="orbit-only experiment: remove absolute_magnitude_h from the features")
    parser.add_argument(
        "--show", action="store_true",
        help="also open every picture in a window (close it to continue)")
    return parser.parse_args()


def _open_with_system_viewer(path):
    """Open an image file with the computer's default picture viewer."""
    import subprocess
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)                       # Windows
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])         # macOS
        else:
            subprocess.Popen(["xdg-open", path])     # Linux
    except Exception as error:
        print("Could not open the picture automatically:", error)
        print("Open it by hand:", path)


def finish_figure(fig, path):
    """
    Save a picture to a file. With --show also display it and WAIT, so the
    pictures appear one after another.
    """
    fig.savefig(path, dpi=130)
    # also keep a copy in <project>/figures/, same sub-folder as in results/
    relative = os.path.relpath(path, RESULTS_FOLDER)
    if not relative.startswith(".."):
        copy_path = os.path.join(FIGURES_FOLDER, relative)
        os.makedirs(os.path.dirname(copy_path), exist_ok=True)
        fig.savefig(copy_path, dpi=130)
    if SHOW_PLOTS:
        print("\nShowing", os.path.basename(path))
        if matplotlib.get_backend().lower() in (
                "agg", "pdf", "svg", "ps", "cairo", "pgf", "template"):
            # This Python has no window support for matplotlib (for example
            # Tkinter is missing). Fall back to the default image viewer.
            _open_with_system_viewer(path)
            input("Press Enter here for the next picture... ")
        else:
            print("(close the window to continue)")
            plt.show()
    plt.close(fig)


def results_dir(include_h):
    """results/with_H  or  results/orbit_only"""
    name = "with_H" if include_h else "orbit_only"
    path = os.path.join(RESULTS_FOLDER, name)
    os.makedirs(path, exist_ok=True)
    return path


# ----------------------------------------------------------------------------
# 2. Cleaning
# ----------------------------------------------------------------------------
def clean_data(df, verbose=False):
    """Return a clean copy of the NASA catalog with the model features added."""
    start = len(df)
    df = df.copy()

    # (a) H = 99.99 is a PLACEHOLDER for 'unknown', not a real measurement.
    #     Rows with a missing H cannot be used either.
    placeholder = (df["absolute_magnitude_h"] >= 90).sum()
    missing_h = df["absolute_magnitude_h"].isna().sum()
    df = df[df["absolute_magnitude_h"].notna() & (df["absolute_magnitude_h"] < 90)]

    # (b) Remove duplicate asteroids if there are any (there are none now).
    df = df.drop_duplicates(subset="neo_reference_id")

    # (c) Feature engineering (formulas live in features.py so the desktop app
    #     builds exactly the same columns). We build ALL candidate columns here;
    #     the config decides which of them the models actually use.
    add_orbit_features(df)
    df["data_arc_days"] = df["data_arc_days"].fillna(df["data_arc_days"].median())

    if verbose:
        print("Rows at start                       :", start)
        print("Removed H = 99.99 placeholders      :", placeholder)
        print("Removed rows with missing H         :", missing_h)
        print("Rows after cleaning                 :", len(df))
    return df.reset_index(drop=True)


def feature_list(include_h=True, config=None):
    """Columns the models use (from the config). Without H: also drop H-derived ones."""
    features = list((config or load_config())["features"])
    if not include_h:
        features = [f for f in features if f not in H_DERIVED]
    return features


# ----------------------------------------------------------------------------
# 3. Load + split
# ----------------------------------------------------------------------------
def load_split(include_h=True, config=None):
    """
    Returns X_train, X_test, y_train, y_test.

    stratify=y keeps the same share of hazardous asteroids (about 6.4%)
    in both train and test, which matters because the classes are imbalanced.
    Every row is a different asteroid, so a plain random split is safe.
    """
    df = clean_data(pd.read_csv(DATA_FILE))
    features = feature_list(include_h, config)
    X = df[features]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

    print("-" * 70)
    print("Features used (" + str(len(features)) + "):", features)
    print("Train rows:", len(X_train), "| Test rows:", len(X_test))
    print("Hazardous share  train: %.2f%%   test: %.2f%%"
          % (100 * y_train.mean(), 100 * y_test.mean()))
    print("-" * 70)
    return X_train, X_test, y_train, y_test


# ----------------------------------------------------------------------------
# 4. Scoring
# ----------------------------------------------------------------------------
def evaluate_and_save(name, model, X_test, y_test, include_h,
                      best_params=None, cv_f1=None):
    """
    Score a trained model on the TEST set, print it, and save:
        results/<mode>/<name>.json              all scores
        results/<mode>/<name>_predictions.csv   true label + probability
        results/<mode>/<name>_confusion.png     confusion matrix picture

    MAIN METRIC = F1 of the hazardous class (class 1).
    Accuracy alone is misleading: predicting 'not hazardous' for everything
    already gives about 93.6% accuracy.
    """
    slug = name.lower().replace(" ", "_")
    folder = results_dir(include_h)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    scores = {
        "model": name,
        "features": "orbit + H" if include_h else "orbit only",
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "pr_auc": average_precision_score(y_test, y_proba),
        "true_negative": int(tn), "false_positive": int(fp),
        "false_negative": int(fn), "true_positive": int(tp),
        "best_params": best_params,
        "cv_f1_on_train": cv_f1,
    }

    print("\nRESULTS for", name, "(" + scores["features"] + ")")
    print(classification_report(
        y_test, y_pred, target_names=["not hazardous", "hazardous"],
        zero_division=0))
    print("Confusion matrix  [[TN FP] [FN TP]]:")
    print(np.array([[tn, fp], [fn, tp]]))
    for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"):
        print("  %-10s %.4f" % (key, scores[key]))

    with open(os.path.join(folder, slug + ".json"), "w") as file:
        json.dump(scores, file, indent=2)
    pd.DataFrame({"y_true": y_test.values, "y_proba": y_proba}).to_csv(
        os.path.join(folder, slug + "_predictions.csv"), index=False)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow([[tn, fp], [fn, tp]], cmap="Blues")
    for (i, j), value in np.ndenumerate([[tn, fp], [fn, tp]]):
        ax.text(j, i, str(value), ha="center", va="center", fontsize=13)
    ax.set_xticks([0, 1], ["not hazardous", "hazardous"])
    ax.set_yticks([0, 1], ["not hazardous", "hazardous"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(name + " - confusion matrix")
    plt.tight_layout()
    finish_figure(fig, os.path.join(folder, slug + "_confusion.png"))

    print("\nSaved to:", folder)
    return scores


def save_feature_importance(name, importances, feature_names, include_h):
    """Horizontal bar chart: which features did the model rely on most."""
    slug = name.lower().replace(" ", "_")
    order = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.barh(np.array(feature_names)[order], np.array(importances)[order],
            color="steelblue")
    ax.set_title(name + " - feature importance")
    plt.tight_layout()
    finish_figure(fig, os.path.join(results_dir(include_h), slug + "_importance.png"))
    print("\nFeature importance:")
    for i in order[::-1]:
        print("  %-22s %.3f" % (feature_names[i], importances[i]))
