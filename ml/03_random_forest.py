"""
03_random_forest.py

Run:  python 03_random_forest.py            (orbit + H)
      python 03_random_forest.py --no-h     (orbit only)

---------------------------------------------------------------------------
VIVA NOTES
---------------------------------------------------------------------------
What is it?
    Many decision trees (we use 200) trained on different random samples of
    the rows (bootstrap) and random subsets of the features. All trees vote.
    This idea is called BAGGING.

Why is it better than one tree?
    One tree overfits and is unstable. Averaging many different trees
    cancels out their individual mistakes (lower variance).

Why is it in our comparison?
    It is the standard strong 'bagging' model for tabular data and works with
    little tuning. No scaling needed.

Hyper-parameters we tune (GridSearchCV, 5-fold CV, scoring = F1):
    max_depth         depth limit of each tree
    min_samples_leaf  minimum asteroids per leaf
    (n_estimators is fixed at 200; more trees rarely hurts, only slower)

Why class_weight="balanced_subsample"?
    Re-balances the rare hazardous class inside every bootstrap sample.

Weakness:
    Less explainable than one tree, and slower. Boosting (next file) often
    squeezes out a little more accuracy by learning from mistakes.
---------------------------------------------------------------------------
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from common import (class_weight_setting, evaluate_and_save, feature_list, get_args, load_split,
                    save_feature_importance)

args = get_args()
include_h = not args.no_h
X_train, X_test, y_train, y_test = load_split(include_h)

search = GridSearchCV(
    RandomForestClassifier(n_estimators=200, class_weight=("balanced_subsample" if class_weight_setting() else None),
                           random_state=42, n_jobs=-1),
    param_grid={
        "max_depth": [10, None],
        "min_samples_leaf": [1, 5],
    },
    scoring="f1",
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
)
search.fit(X_train, y_train)
model = search.best_estimator_

print("Best parameters:", search.best_params_)
print("Best cross-validated F1 (train only): %.4f" % search.best_score_)

evaluate_and_save("Random Forest", model, X_test, y_test, include_h,
                  best_params=search.best_params_, cv_f1=search.best_score_)
save_feature_importance("Random Forest", model.feature_importances_,
                        feature_list(include_h), include_h)
