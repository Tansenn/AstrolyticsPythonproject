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
