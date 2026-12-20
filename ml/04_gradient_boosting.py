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
