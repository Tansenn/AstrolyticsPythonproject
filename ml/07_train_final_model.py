"""
07_train_final_model.py  -  train the model that the DESKTOP APP uses.

Run:  python 07_train_final_model.py

The comparison scripts (01-06) only SCORE models. This file trains the winner
(Random Forest, highest F1 in results/with_H/comparison_table.csv) once, on the
same 80% training split, and saves it so the app can load it:

    ../models/hazard_model.joblib   the trained pipeline/model
    ../models/model_card.json       features, test scores, library versions, date

The app (ml_service.py) loads these files. If they are missing or were made
with a different scikit-learn version, the app simply runs this training again.
"""

import json
import os
import sys
from datetime import date

import joblib
import sklearn
from sklearn.ensemble import RandomForestClassifier

from common import (PROJECT_FOLDER, RANDOM_STATE, RESULTS_FOLDER, TARGET,
                    class_weight_setting, feature_list, load_config, load_split)
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)


def train_and_save(verbose=True):
    models_dir = os.path.join(PROJECT_FOLDER, "models")
    os.makedirs(models_dir, exist_ok=True)

    # best hyper-parameters found by GridSearchCV in 03_random_forest.py
    params = {"max_depth": None, "min_samples_leaf": 5}
    tuned = os.path.join(RESULTS_FOLDER, "with_H", "random_forest.json")
    if os.path.exists(tuned):
        with open(tuned) as file:
            saved = json.load(file).get("best_params") or {}
        params.update({k: v for k, v in saved.items() if k in params})

    X_train, X_test, y_train, y_test = load_split(include_h=True)
    model = RandomForestClassifier(
        n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1,
        class_weight="balanced_subsample" if class_weight_setting() else None, **params)
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    scores = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
        "pr_auc": average_precision_score(y_test, proba),
    }
    card = {
        "model": "Random Forest",
        "target": TARGET,
        "features": list(X_train.columns),
        "preprocessing_config": load_config(),
        "hyperparameters": params,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_scores": {k: round(float(v), 4) for k, v in scores.items()},
        "sklearn_version": sklearn.__version__,
        "python_version": sys.version.split()[0],
        "trained_on": date.today().isoformat(),
    }
    joblib.dump(model, os.path.join(models_dir, "hazard_model.joblib"), compress=3)
    with open(os.path.join(models_dir, "model_card.json"), "w") as file:
        json.dump(card, file, indent=2)
    if verbose:
        print("Saved model and model card to", models_dir)
        print("Test scores:", card["test_scores"])
    return card


if __name__ == "__main__":
    train_and_save()
