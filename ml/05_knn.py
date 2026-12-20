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
