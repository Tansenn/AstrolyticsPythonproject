"""
01_logistic_regression.py  -  BASE MODEL

Run:  python 01_logistic_regression.py            (orbit + H)
      python 01_logistic_regression.py --no-h     (orbit only)

---------------------------------------------------------------------------
VIVA NOTES
---------------------------------------------------------------------------
What is it?
    A linear model. It gives every feature a weight, adds them up, and
    squeezes the sum into a probability between 0 and 1 (sigmoid function).
    Above 0.5 -> hazardous.

Why is it our BASE model?
    It is the simplest sensible classifier. Every other model must beat it,
    otherwise the extra complexity is not worth it.

Why a scaler, and which one?
    Features have different ranges (H is about 20, inclination 0-60).
    Logistic regression is sensitive to scale. In 00b_preprocessing_experiments
    we TRIED six scalers (none, standard, minmax, robust, quantile, power) and
    PowerTransformer won, so make_scaler() in common.py uses it. It sits inside
    a Pipeline so it learns ONLY from training data (no leakage).

Why class weights?
    Only 6.4% of asteroids are hazardous. Weighting the rare class makes its
    mistakes cost more (experiment stage 5: weights 0.541 vs none 0.515 F1).

Weakness / what the experiments showed:
    The real rule (H <= 22 AND the orbit comes close to Earth's orbit) is
    not a straight line. With the raw columns the base model scored only
    F1 0.40. After we ADDED the features h_le_22 and radial_gap_au (found in
    the preprocessing experiments) it jumped to 0.545. The linear model needed
    us to hand it the rule; trees find such thresholds on their own.
---------------------------------------------------------------------------
"""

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
