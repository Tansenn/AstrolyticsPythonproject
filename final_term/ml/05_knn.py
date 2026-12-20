"""
05_knn.py  -  K-Nearest Neighbors

Run:  python 05_knn.py            (orbit + H)
      python 05_knn.py --no-h     (orbit only)

---------------------------------------------------------------------------
VIVA NOTES
---------------------------------------------------------------------------
What is it?
    No training in the usual sense. To classify a new asteroid, find the K
    most similar asteroids (closest in feature space) and let them vote.
    "You are like your neighbours."

Why is it in our comparison?
    It is a completely different family from the others: linear (LR), single
    tree, bagging (RF), boosting (GB), and now DISTANCE-BASED (KNN).

Why a scaler is REQUIRED here:
    KNN uses distances. Without scaling, a feature with a big range (like H)
    would dominate the distance and the others would be ignored.
    (Experiment: no scaler 0.407 F1 vs about 0.49 with one.) The scaler is the
    one that won our trial-and-error stage 1 (see make_scaler in common.py).

Hyper-parameters we tune (GridSearchCV, 5-fold CV, scoring = F1):
    n_neighbors  K. Small K = noisy/overfit, large K = too smooth.
    weights      'uniform' = equal votes, 'distance' = closer neighbours
                 count more.

Weakness:
    KNN has no class_weight option, so with only 6.4% hazardous asteroids
    the neighbours are mostly 'not hazardous' and recall suffers.
    It is also slow at prediction time and has no feature importance.
---------------------------------------------------------------------------
"""

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from common import evaluate_and_save, get_args, load_split, make_scaler

args = get_args()
include_h = not args.no_h
X_train, X_test, y_train, y_test = load_split(include_h)

pipeline = Pipeline([
    ("scale", make_scaler()),
    ("classifier", KNeighborsClassifier()),
])
search = GridSearchCV(
    pipeline,
    param_grid={
        "classifier__n_neighbors": [3, 5, 11, 21],
        "classifier__weights": ["uniform", "distance"],
    },
    scoring="f1",
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    n_jobs=-1,
)
search.fit(X_train, y_train)
model = search.best_estimator_

print("Best parameters:", search.best_params_)
print("Best cross-validated F1 (train only): %.4f" % search.best_score_)

evaluate_and_save("KNN", model, X_test, y_test, include_h,
                  best_params=search.best_params_, cv_f1=search.best_score_)
