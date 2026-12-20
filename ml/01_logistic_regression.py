from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from common import (class_weight_setting, evaluate_and_save, feature_list,
                    get_args, load_split, make_scaler)

args = get_args()
include_h = not args.no_h
X_train, X_test, y_train, y_test = load_split(include_h)

# Base model: no tuning on purpose
model = Pipeline([
    ("scale", make_scaler()),
    ("classifier", LogisticRegression(
        class_weight=class_weight_setting(), max_iter=1000, random_state=42)),
])
model.fit(X_train, y_train)

evaluate_and_save("Logistic Regression", model, X_test, y_test, include_h)

# Positive weight = pushes towards 'hazardous', negative = away from it
print("\nLearned weights (features are standardised):")
weights = model.named_steps["classifier"].coef_[0]
for feature, weight in sorted(zip(feature_list(include_h), weights),
                              key=lambda pair: -abs(pair[1])):
    print("  %-22s %+.3f" % (feature, weight))
