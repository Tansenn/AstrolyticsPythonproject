"""
00b_preprocessing_experiments.py  -  TRIAL AND ERROR on preprocessing

Run:  python 00b_preprocessing_experiments.py            (all stages, 10-20 min)
      python 00b_preprocessing_experiments.py --stage 3  (only one stage; stages
                                                          1-2 must have run before)

---------------------------------------------------------------------------
WHY THIS FILE EXISTS
---------------------------------------------------------------------------
Our instructor asked us to "experiment with different preprocessing
techniques through trial and error to improve model performance".
This file does exactly that, in a controlled way:

  * It tries MANY preprocessing options (scalers, transforms, new features,
    removing features, imbalance handling).
  * Every option is scored with 3-fold cross-validation on the TRAIN set
    only, using all 5 model types. The TEST set is never touched here, so the
    final test scores stay honest.
  * An option is ADOPTED only if it improves the average F1 by at least
    MIN_GAIN (0.003). Otherwise we keep what we had (simpler wins).
  * The winners are written to  preprocessing_config.json  and EVERY model
    file then uses them automatically.
  * Everything tried (the good and the bad) is saved to
    results/preprocessing/trial_log.csv  -> this is our evidence in the viva.

The 5 stages ("greedy" search: the winner of one stage is kept for the next)
  1. Scaling            none / standard / minmax / robust / quantile / power
  2. Orbit-size column  raw / log / clipped+log
  3. New features       forward selection: add one candidate at a time
  4. Remove features    drop one feature at a time if it does not help
  5. Class imbalance    nothing / class weights / oversample / undersample

Fast versions of the models are used here (fewer trees etc.) so that many
trials are possible. The final tuned models are trained in files 01-05.
---------------------------------------------------------------------------
"""

import argparse
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from common import (BASELINE_CONFIG, CONFIG_FILE, DATA_FILE, RANDOM_STATE,
                    RESULTS_FOLDER, TARGET, TEST_SIZE, clean_data,
                    finish_figure, make_scaler)

MIN_GAIN = 0.003          # an option must beat the current best by this much
ALL_MODELS = ["Logistic Regression", "Decision Tree", "Random Forest",
              "Gradient Boosting", "KNN"]
OUT = os.path.join(RESULTS_FOLDER, "preprocessing")
STATE_FILE = os.path.join(OUT, "state.json")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------------------
# Data: only the TRAIN part of the usual 80/20 split is used in this file
# ---------------------------------------------------------------------------
df = clean_data(pd.read_csv(DATA_FILE))
train_idx, _ = train_test_split(df.index, test_size=TEST_SIZE,
                                stratify=df[TARGET], random_state=RANDOM_STATE)
train = df.loc[train_idx].reset_index(drop=True)
y_train = train[TARGET]
folds = list(StratifiedKFold(n_splits=3, shuffle=True,
                             random_state=RANDOM_STATE).split(train, y_train))


# ---------------------------------------------------------------------------
# Fast model factory
# ---------------------------------------------------------------------------
def make_model(kind, scaler, class_weight):
    if kind == "Logistic Regression":
        return Pipeline([("scale", make_scaler(scaler)),
                         ("clf", LogisticRegression(class_weight=class_weight,
                                                    max_iter=1000))])
    if kind == "Decision Tree":
        return DecisionTreeClassifier(max_depth=8, min_samples_leaf=5,
                                      class_weight=class_weight,
                                      random_state=42)
    if kind == "Random Forest":
        cw = "balanced_subsample" if class_weight else None
        return RandomForestClassifier(n_estimators=60, max_depth=12,
                                      min_samples_leaf=3, class_weight=cw,
                                      n_jobs=-1, random_state=42)
    if kind == "Gradient Boosting":
        return HistGradientBoostingClassifier(max_iter=150,
                                              class_weight=class_weight,
                                              random_state=42)
    return Pipeline([("scale", make_scaler(scaler)),
                     ("clf", KNeighborsClassifier(n_neighbors=11,
                                                  weights="distance"))])


def resample(X, y, how, seed=42):
    """Random over/under sampling. Done INSIDE each fold, on training rows only."""
    rng = np.random.RandomState(seed)
    pos = np.where(y.values == 1)[0]
    neg = np.where(y.values == 0)[0]
    if how == "oversample":
        pos = rng.choice(pos, size=len(neg), replace=True)
    elif how == "undersample":
        neg = rng.choice(neg, size=len(pos), replace=False)
    keep = rng.permutation(np.concatenate([pos, neg]))
    return X.iloc[keep], y.iloc[keep]


def score(features, scaler, imbalance, models):
    """Mean cross-validated F1 for every model in `models`."""
    class_weight = "balanced" if imbalance == "class_weight" else None
    X = train[features]
    result = {}
    for kind in models:
        f1s = []
        for tr, va in folds:
            X_tr, y_tr = X.iloc[tr], y_train.iloc[tr]
            if imbalance in ("oversample", "undersample"):
                X_tr, y_tr = resample(X_tr, y_tr, imbalance)
            model = make_model(kind, scaler, class_weight).fit(X_tr, y_tr)
            f1s.append(f1_score(y_train.iloc[va], model.predict(X.iloc[va])))
        result[kind] = float(np.mean(f1s))
    return result


# ---------------------------------------------------------------------------
# Trial bookkeeping
# ---------------------------------------------------------------------------
log = []


def trial(stage, label, features, scaler, imbalance, models=ALL_MODELS):
    started = time.time()
    scores = score(features, scaler, imbalance, models)
    mean = float(np.mean(list(scores.values())))
    row = {"stage": stage, "trial": label, "n_features": len(features),
           "scaler": scaler, "imbalance": imbalance, "mean_f1": round(mean, 4),
           "decision": "", "features": ", ".join(features)}
    row.update({m: round(scores.get(m, np.nan), 4) for m in ALL_MODELS})
    log.append(row)
    parts = "  ".join("%s %.3f" % (m.split()[0][:4], v) for m, v in scores.items())
    print("  %-34s mean F1 %.4f   [%s]  (%ds)"
          % (label, mean, parts, time.time() - started), flush=True)
    return mean, row


def decide(rows, winner_row, keep_label):
    for r in rows:
        r["decision"] = "ADOPTED" if r is winner_row else "rejected"
    print("  -> kept:", keep_label, "\n", flush=True)


def save_state(config):
    with open(STATE_FILE, "w") as file:
        json.dump({"config": config, "log": log}, file, indent=1)
    pd.DataFrame(log).to_csv(os.path.join(OUT, "trial_log.csv"), index=False)


# ---------------------------------------------------------------------------
# The five stages
# ---------------------------------------------------------------------------
def stage1_scaling(config):
    print("STAGE 1 - SCALING  (only matters for Logistic Regression and KNN)")
    models = ["Logistic Regression", "KNN"]
    rows = []
    for name in ["none", "standard", "minmax", "robust", "quantile", "power"]:
        _, row = trial(1, "scaler = " + name, config["features"], name,
                       config["imbalance"], models)
        rows.append(row)
    best = max(rows, key=lambda r: r["mean_f1"])
    config["scaler"] = best["scaler"]
    decide(rows, best, "scaler = " + best["scaler"])


def stage2_orbit_size(config):
    print("STAGE 2 - HOW TO USE THE SEMI-MAJOR AXIS (orbit size, extreme values up to 2946 AU)")
    options = {"raw (no transform)": "semi_major_axis_au",
               "log": "log_semi_major_axis",
               "clip at 3.1 AU, then log": "clip_log_semi_major_axis"}
    current = [f for f in config["features"] if "semi_major_axis" in f][0]
    rows = []
    for label, column in options.items():
        feats = [column if f == current else f for f in config["features"]]
        _, row = trial(2, "orbit size: " + label, feats, config["scaler"],
                       config["imbalance"])
        row["_col"] = column
        rows.append(row)
    best = max(rows, key=lambda r: r["mean_f1"])
    cur_row = [r for r in rows if r["_col"] == current][0]
    if best["mean_f1"] - cur_row["mean_f1"] < MIN_GAIN:
        best = cur_row
    config["features"] = [best["_col"] if f == current else f
                          for f in config["features"]]
    for r in rows:
        r.pop("_col")
    decide(rows, best, best["trial"])


# candidates we are allowed to add (physically meaningful, no leakage)
ALLOWED = {
    "log_aphelion_au": "farthest distance from the Sun, log",
    "radial_gap_au": "gap between asteroid orbit and Earth's orbit (stand-in for MOID)",
    "earth_crossing": "1 if the orbit overlaps Earth's orbit distance",
    "h_le_22": "1 if H <= 22 (NASA's size rule for 'hazardous')",
}
# candidates we TEST to show why we do not use them
FORBIDDEN = {
    "data_arc_days": "NOT ALLOWED: how long it was observed (a telescope property, not the orbit)",
    "is_sentry_object": "NOT ALLOWED: a NASA impact-risk flag from the same analysis as the label",
}


def stage3_new_features(config):
    print("STAGE 3 - NEW FEATURES (forward selection: add the best one, repeat)")
    current_mean, _ = trial(3, "start: current features", config["features"],
                            config["scaler"], config["imbalance"])
    log[-1]["decision"] = "reference"
    remaining = dict(ALLOWED)
    for round_no in range(1, len(ALLOWED) + 1):
        print(" round", round_no)
        rows = []
        for column in remaining:
            _, row = trial(3, "add " + column, config["features"] + [column],
                           config["scaler"], config["imbalance"])
            row["_col"] = column
            rows.append(row)
        best = max(rows, key=lambda r: r["mean_f1"])
        gain = best["mean_f1"] - current_mean
        for r in rows:
            r["decision"] = "rejected"
        if gain >= MIN_GAIN:
            best["decision"] = "ADOPTED"
            config["features"].append(best["_col"])
            current_mean = best["mean_f1"]
            del remaining[best["_col"]]
            print("  -> added %s (+%.4f)\n" % (best["_col"], gain), flush=True)
        else:
            print("  -> nothing improves by >= %.3f, stop adding\n" % MIN_GAIN,
                  flush=True)
            for r in rows:
                r.pop("_col")
            break
        for r in rows:
            r.pop("_col")
    for r in log:
        r.pop("_col", None)
    print(" Features we also TESTED but never allow (for the viva):")
    for column, why in FORBIDDEN.items():
        _, row = trial(3, "add " + column, config["features"] + [column],
                       config["scaler"], config["imbalance"])
        row["decision"] = why
    print()


def stage4_remove_features(config):
    print("STAGE 4 - REMOVE FEATURES (drop one at a time)")
    print("  A feature is dropped only if the mean F1 does not fall AND no single")
    print("  model gets worse by more than 0.005 (we do not want to hurt any model).")
    base_mean, base_row = trial(4, "start: current features", config["features"],
                                config["scaler"], config["imbalance"])
    base_row["decision"] = "reference"
    for feature in list(config["features"]):
        if len(config["features"]) <= 3:
            break
        feats = [f for f in config["features"] if f != feature]
        mean, row = trial(4, "drop " + feature, feats, config["scaler"],
                          config["imbalance"])
        worst = max(base_row[m] - row[m] for m in ALL_MODELS)
        if mean >= base_mean - 0.001 and worst <= 0.005:
            row["decision"] = "ADOPTED (dropped)"
            config["features"] = feats
            base_mean, base_row = mean, row
            print("  -> dropped", feature, "\n", flush=True)
        else:
            row["decision"] = "rejected (it matters)"
    print()


def stage5_imbalance(config):
    print("STAGE 5 - CLASS IMBALANCE (only 6.4% hazardous)")
    rows = []
    for how in ["none", "class_weight", "oversample", "undersample"]:
        _, row = trial(5, "imbalance = " + how, config["features"],
                       config["scaler"], how)
        rows.append(row)
    # oversample/undersample are tested, but cannot be adopted: inside
    # GridSearchCV they would copy rows between train and validation folds
    # (data leakage) unless we add the extra 'imbalanced-learn' library.
    eligible = [r for r in rows if r["imbalance"] in ("none", "class_weight")]
    best = max(eligible, key=lambda r: r["mean_f1"])
    config["imbalance"] = best["imbalance"]
    decide(rows, best, "imbalance = " + best["imbalance"])
    for r in rows:
        if r["imbalance"] in ("oversample", "undersample") and r["mean_f1"] > best["mean_f1"]:
            r["decision"] = "rejected (better, but cannot be used safely without imbalanced-learn)"


STAGES = {1: stage1_scaling, 2: stage2_orbit_size, 3: stage3_new_features,
          4: stage4_remove_features, 5: stage5_imbalance}


def summary_and_chart(config):
    print("=" * 70)
    print("BEFORE vs AFTER  (3-fold CV on TRAIN data, fast models)")
    print("=" * 70)
    before = score(BASELINE_CONFIG["features"], BASELINE_CONFIG["scaler"],
                   BASELINE_CONFIG["imbalance"], ALL_MODELS)
    after = score(config["features"], config["scaler"], config["imbalance"],
                  ALL_MODELS)
    table = pd.DataFrame({"before (baseline)": before, "after (tuned)": after})
    table.loc["MEAN"] = table.mean()
    table["change"] = table["after (tuned)"] - table["before (baseline)"]
    print(table.round(4).to_string())
    table.round(4).to_csv(os.path.join(OUT, "before_after_cv.csv"))
    print("\nFinal preprocessing config:")
    print(json.dumps(config, indent=2))

    trials = pd.DataFrame(log)
    colors = ["seagreen" if str(d).startswith("ADOPTED") else
              "firebrick" if str(d).startswith("NOT ALLOWED") else "lightgray"
              for d in trials["decision"]]
    fig, ax = plt.subplots(figsize=(10, max(6, 0.28 * len(trials))))
    ax.barh(range(len(trials)), trials["mean_f1"], color=colors)
    ax.set_yticks(range(len(trials)),
                  ["S%d  %s" % (s, t) for s, t in zip(trials["stage"], trials["trial"])],
                  fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Mean F1 over 5 models (cross-validation on train data)")
    ax.set_title("Preprocessing trials  (green = adopted, red = tested but not allowed)")
    lo = trials["mean_f1"].min()
    ax.set_xlim(max(0, lo - 0.05), trials["mean_f1"].max() + 0.02)
    plt.tight_layout()
    finish_figure(fig, os.path.join(OUT, "preprocessing_trials.png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, choices=range(1, 6),
                        help="run only this stage (needs earlier stages done)")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    if args.stage and args.stage > 1:
        with open(STATE_FILE) as file:
            saved = json.load(file)
        config, log[:] = saved["config"], saved["log"]
        stages_to_run = [args.stage]
    else:
        config = json.loads(json.dumps(BASELINE_CONFIG))
        stages_to_run = [args.stage] if args.stage else [1, 2, 3, 4, 5]

    for number in stages_to_run:
        STAGES[number](config)
        save_state(config)

    if args.stage is None or args.stage == 5:
        with open(CONFIG_FILE, "w") as file:
            json.dump(config, file, indent=2)
        print("Saved", CONFIG_FILE, "- all model files now use it.\n")
        summary_and_chart(config)
