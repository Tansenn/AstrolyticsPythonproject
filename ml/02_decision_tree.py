import os

import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, plot_tree

from common import (class_weight_setting, evaluate_and_save, feature_list, finish_figure, get_args,
                    load_split, results_dir, save_feature_importance)

args = get_args()
include_h = not args.no_h
X_train, X_test, y_train, y_test = load_split(include_h)

search = GridSearchCV(
    DecisionTreeClassifier(class_weight=class_weight_setting(), random_state=42),
    param_grid={
        "max_depth": [3, 5, 8, 12, None],
        "min_samples_leaf": [1, 5, 20],
    },
    scoring="f1",
    cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
    n_jobs=-1,
)
search.fit(X_train, y_train)
model = search.best_estimator_

print("Best parameters:", search.best_params_)
print("Best cross-validated F1 (train only): %.4f" % search.best_score_)

evaluate_and_save("Decision Tree", model, X_test, y_test, include_h,
                  best_params=search.best_params_, cv_f1=search.best_score_)
save_feature_importance("Decision Tree", model.feature_importances_,
                        feature_list(include_h), include_h)

# Draw the top 3 levels of the tree (easy to show in the viva)
fig, ax = plt.subplots(figsize=(16, 7))
plot_tree(model, max_depth=3, feature_names=feature_list(include_h),
          class_names=["not hazardous", "hazardous"], filled=True,
          fontsize=7, ax=ax)
plt.tight_layout()
finish_figure(fig, os.path.join(results_dir(include_h), "decision_tree_diagram.png"))
