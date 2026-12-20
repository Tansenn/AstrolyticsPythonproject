"""
04_gradient_boosting.py

Run:  python 04_gradient_boosting.py            (orbit + H)
      python 04_gradient_boosting.py --no-h     (orbit only)

---------------------------------------------------------------------------
VIVA NOTES
---------------------------------------------------------------------------
What is it?
    Trees are built ONE AFTER ANOTHER. Each new small tree is trained to fix
    the mistakes of all previous trees. This idea is called BOOSTING.
    (Random forest = trees in parallel, boosting = trees in sequence.)

Which implementation?
    HistGradientBoostingClassifier from scikit-learn - the same idea as
    XGBoost / LightGBM, fast, and needs no extra install.
    It groups feature values into bins (histograms) which makes it quick.

Why is it in our comparison?
    Usually the strongest model on tabular data like ours.

Hyper-parameters we tune (GridSearchCV, 5-fold CV, scoring = F1):
    learning_rate   how much each new tree is allowed to correct (small =
                    careful, needs more trees)
    max_iter        number of trees
    max_leaf_nodes  size of each tree (small trees = weak learners)

Weakness:
    More hyper-parameters and easier to overfit if tuned badly.
    Hardest to explain to a non-technical audience.
---------------------------------------------------------------------------
"""

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from common import (class_weight_setting, evaluate_and_save, feature_list, get_args, load_split,
                    save_feature_importance)

args = get_args()
include_h = not args.no_h
X_train, X_test, y_train, y_test = load_split(include_h)

search = GridSearchCV(
    HistGradientBoostingClassifier(class_weight=class_weight_setting(),
                                   random_state=42),
    param_grid={
        "learning_rate": [0.05, 0.1],
        "max_iter": [200, 400],
        "max_leaf_nodes": [15, 31],
    },
    scoring="f1",
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    n_jobs=-1,
)
search.fit(X_train, y_train)
model = search.best_estimator_

print("Best parameters:", search.best_params_)
print("Best cross-validated F1 (train only): %.4f" % search.best_score_)

evaluate_and_save("Gradient Boosting", model, X_test, y_test, include_h,
                  best_params=search.best_params_, cv_f1=search.best_score_)

# This model has no built-in feature_importances_, so we use PERMUTATION
# importance: shuffle one feature and see how much the F1 score drops.
result = permutation_importance(model, X_test, y_test, scoring="f1",
                                n_repeats=5, random_state=42)
save_feature_importance("Gradient Boosting", result.importances_mean,
                        feature_list(include_h), include_h)
