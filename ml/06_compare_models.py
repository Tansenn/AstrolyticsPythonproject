"""
06_compare_models.py  -  put all 5 models side by side.

Run AFTER the five model files:
    python 06_compare_models.py            (orbit + H results)
    python 06_compare_models.py --no-h     (orbit only results)

Reads the saved results from results/<mode>/ and creates:
    comparison_table.csv   all scores, best model first
    comparison_bars.png    bar chart of the main metrics
    comparison_curves.png  ROC curve and Precision-Recall curve
If both modes have been run it also prints the effect of removing H.
"""

import glob
import json
import os

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from common import RESULTS_FOLDER, finish_figure, get_args, results_dir

MODEL_ORDER = ["Logistic Regression", "Decision Tree", "Random Forest",
               "Gradient Boosting", "KNN"]


def load_mode(include_h):
    folder = results_dir(include_h)
    rows = []
    for path in glob.glob(os.path.join(folder, "*.json")):
        with open(path) as file:
            rows.append(json.load(file))
    return pd.DataFrame(rows), folder


args = get_args()
include_h = not args.no_h
table, folder = load_mode(include_h)
if table.empty:
    raise SystemExit("No results found. Run the five model files first.")

table = table.sort_values("f1", ascending=False).reset_index(drop=True)
metrics = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]

print("\nMODEL COMPARISON  (" + table["features"].iloc[0] + ")  - sorted by F1")
print(table[["model"] + metrics].round(4).to_string(index=False))
print("\nBest model by F1:", table.loc[0, "model"])
print("Base model (Logistic Regression) F1:",
      round(table.loc[table.model == "Logistic Regression", "f1"].iloc[0], 4))
table.drop(columns=["best_params"]).assign(
    best_params=table["best_params"].astype(str)
).to_csv(os.path.join(folder, "comparison_table.csv"), index=False)

# ---- bar chart ---------------------------------------------------------------
ordered = table.set_index("model").reindex(
    [m for m in MODEL_ORDER if m in set(table.model)])
ax = ordered[metrics].plot(kind="bar", figsize=(11, 5), width=0.8)
ax.set_title("Model comparison - " + table["features"].iloc[0])
ax.set_ylabel("Score (test set)")
ax.set_xlabel("")
ax.set_ylim(0, 1.05)
plt.xticks(rotation=15)
plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=6)
plt.tight_layout()
finish_figure(ax.figure, os.path.join(folder, "comparison_bars.png"))

# ---- ROC and precision-recall curves ----------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
for name in ordered.index:
    slug = name.lower().replace(" ", "_")
    pred = pd.read_csv(os.path.join(folder, slug + "_predictions.csv"))
    fpr, tpr, _ = roc_curve(pred.y_true, pred.y_proba)
    prec, rec, _ = precision_recall_curve(pred.y_true, pred.y_proba)
    ax[0].plot(fpr, tpr, label=name)
    ax[1].plot(rec, prec, label=name)
ax[0].plot([0, 1], [0, 1], "k--", linewidth=0.8)
ax[0].set_title("ROC curve")
ax[0].set_xlabel("False positive rate")
ax[0].set_ylabel("True positive rate")
ax[1].set_title("Precision-Recall curve (better for imbalanced data)")
ax[1].set_xlabel("Recall")
ax[1].set_ylabel("Precision")
ax[0].legend()
plt.tight_layout()
finish_figure(fig, os.path.join(folder, "comparison_curves.png"))
print("\nSaved comparison_table.csv, comparison_bars.png, comparison_curves.png in")
print(folder)

# ---- before vs after the preprocessing experiments --------------------------
baseline_file = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "baseline_v1",
    ("with_H" if include_h else "orbit_only") + "_comparison_table.csv")
if os.path.exists(baseline_file):
    old = pd.read_csv(baseline_file)[["model", "f1"]].rename(
        columns={"f1": "f1_before"})
    new = table[["model", "f1"]].rename(columns={"f1": "f1_after"})
    change = old.merge(new, on="model")
    change["change"] = change["f1_after"] - change["f1_before"]
    print("\nBEFORE vs AFTER the preprocessing experiments (F1 on the TEST set):")
    print(change.round(4).to_string(index=False))
    change.round(4).to_csv(os.path.join(folder, "before_after_test.csv"), index=False)

# ---- effect of removing H ------------------------------------------------------
with_h, _ = load_mode(True)
without_h, _ = load_mode(False)
if len(with_h) and len(without_h):
    both = with_h[["model", "f1"]].merge(
        without_h[["model", "f1"]], on="model", suffixes=("_orbit+H", "_orbit_only"))
    both["drop"] = both["f1_orbit+H"] - both["f1_orbit_only"]
    print("\nEFFECT OF REMOVING H (F1 score):")
    print(both.round(4).to_string(index=False))
    both.round(4).to_csv(os.path.join(RESULTS_FOLDER, "h_ablation.csv"), index=False)
