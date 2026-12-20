"""
ml_service.py  -  the bridge between the desktop app and the machine learning part.

What it does
    * loads the trained Random Forest (models/hazard_model.joblib), or trains it
      again by running ml/07_train_final_model.py if the file is missing or was
      saved by a different scikit-learn version
    * predicts "potentially hazardous?" from four orbit numbers
    * looks up an app record in the NASA catalog (to get its orbit numbers)
    * loads the model comparison tables and the cleaned catalog for the charts

This file has NO Tkinter code, so it can be tested on its own:
    python ml_service.py

IMPORTANT - EDUCATIONAL USE ONLY
    The label that the model learns is NASA's `is_potentially_hazardous` catalog
    flag (an orbit + size rule). The model is NOT an impact warning system.
"""

import json
import math
import os
import subprocess
import sys

import pandas as pd

BASE_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
ML_FOLDER = os.path.join(BASE_FOLDER, "ml")
MODEL_FILE = os.path.join(BASE_FOLDER, "models", "hazard_model.joblib")
CARD_FILE = os.path.join(BASE_FOLDER, "models", "model_card.json")
CATALOG_FILE = os.path.join(BASE_FOLDER, "data", "ml_asteroid_catalog.csv")
RESULTS_FOLDER = os.path.join(ML_FOLDER, "results")

# features.py lives in ml/ and imports only numpy + pandas (no matplotlib backend change)
if ML_FOLDER not in sys.path:
    sys.path.insert(0, ML_FOLDER)
from features import add_neo_group, add_orbit_features, features_from_elements, neo_group  # noqa: E402


class MLUnavailable(Exception):
    """Raised when the model cannot be loaded or trained (message is shown to the user)."""


# ---------------------------------------------------------------------------
# Input checking (same style as validation.py: returns (ok, value_or_message))
# ---------------------------------------------------------------------------
def check_orbit_inputs(a, e, i, h):
    """Validate the four numbers typed in the Hazard Predictor form."""
    rules = (
        ("Semi-major axis (AU)", a, 0.3, 50.0),
        ("Eccentricity", e, 0.0, 0.999),
        ("Inclination (degrees)", i, 0.0, 180.0),
        ("Absolute magnitude H", h, 5.0, 35.0),
    )
    values = []
    for label, raw, low, high in rules:
        try:
            number = float(str(raw).strip())
        except ValueError:
            return False, label + " must be a number."
        if not math.isfinite(number) or number < low or number > high:
            return False, "%s must be between %g and %g." % (label, low, high)
        values.append(number)
    a_value, e_value = values[0], values[1]
    if a_value * (1 - e_value) <= 0:
        return False, "This orbit would pass through the Sun. Check a and eccentricity."
    return True, tuple(values)


# ---------------------------------------------------------------------------
# Loading / training
# ---------------------------------------------------------------------------
def train_model_again():
    """Run ml/07_train_final_model.py in a separate process (takes a few seconds)."""
    script = os.path.join(ML_FOLDER, "07_train_final_model.py")
    if not os.path.exists(script) or not os.path.exists(CATALOG_FILE):
        raise MLUnavailable(
            "The training script or data/ml_asteroid_catalog.csv is missing, "
            "so the model cannot be trained.")
    try:
        result = subprocess.run([sys.executable, script], cwd=ML_FOLDER,
                                capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise MLUnavailable("Training the model failed: " + str(error)) from error
    if result.returncode != 0:
        raise MLUnavailable("Training the model failed:\n" + result.stderr[-600:])


def _read_card():
    try:
        with open(CARD_FILE, "r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, ValueError):
        return None


def load_predictor():
    """
    Return a ready HazardPredictor. Retrains automatically (one time) when the
    saved model is missing, unreadable, or made by another scikit-learn version.
    """
    try:
        import joblib
        import sklearn
    except ImportError as error:
        raise MLUnavailable(
            "scikit-learn is not installed. Run:  python -m pip install -r requirements.txt"
        ) from error

    def try_load():
        card = _read_card()
        if card is None or not os.path.exists(MODEL_FILE):
            return None
        if card.get("sklearn_version") != sklearn.__version__:
            return None
        try:
            return HazardPredictor(joblib.load(MODEL_FILE), card)
        except Exception:               # corrupt or incompatible pickle
            return None

    predictor = try_load()
    if predictor is None:
        train_model_again()
        predictor = try_load()
    if predictor is None:
        raise MLUnavailable("The trained model could not be loaded after training.")
    return predictor


# ---------------------------------------------------------------------------
# The predictor
# ---------------------------------------------------------------------------
class HazardPredictor:
    def __init__(self, model, card):
        self.model = model
        self.card = card
        self.feature_names = card["features"]
        self._catalog = None

    # ---- prediction -------------------------------------------------------
    def predict(self, semi_major_axis_au, eccentricity, inclination_deg, h):
        """Return a dictionary with the probability, the label and some context."""
        row = features_from_elements(semi_major_axis_au, eccentricity,
                                     inclination_deg, h, self.feature_names)
        probability = float(self.model.predict_proba(row)[0, 1])
        label = int(self.model.predict(row)[0])
        perihelion = semi_major_axis_au * (1 - eccentricity)
        aphelion = semi_major_axis_au * (1 + eccentricity)
        return {
            "probability": probability,
            "label": label,
            "group": neo_group(semi_major_axis_au, eccentricity),
            "perihelion_au": perihelion,
            "aphelion_au": aphelion,
            "h_le_22": h <= 22,
        }

    # ---- catalog lookup ---------------------------------------------------
    def catalog(self):
        if self._catalog is None:
            if not os.path.exists(CATALOG_FILE):
                raise MLUnavailable("data/ml_asteroid_catalog.csv was not found.")
            self._catalog = pd.read_csv(
                CATALOG_FILE, dtype={"neo_reference_id": str, "designation": str})
        return self._catalog

    def lookup(self, asteroid_id, name=""):
        """
        Find an app record in the NASA catalog. First by id (the catalog's
        neo_reference_id), then by the leading number of the name
        ("99942 Apophis" -> designation 99942). Returns a dict or None.
        """
        catalog = self.catalog()
        match = catalog[catalog["neo_reference_id"] == str(asteroid_id).strip()]
        if match.empty and name:
            first = str(name).strip().split(" ")[0]
            if first.isdigit():
                match = catalog[catalog["designation"] == first]
        if match.empty:
            return None
        row = match.iloc[0]
        return {
            "name": row["name"],
            "semi_major_axis_au": float(row["semi_major_axis_au"]),
            "eccentricity": float(row["eccentricity"]),
            "inclination_deg": float(row["inclination_deg"]),
            "absolute_magnitude_h": float(row["absolute_magnitude_h"]),
            "nasa_flag": int(row["is_potentially_hazardous"]),
        }

    def feature_importance(self):
        """Pairs (feature, importance) sorted from small to large, or []."""
        importances = getattr(self.model, "feature_importances_", None)
        if importances is None:
            return []
        return sorted(zip(self.feature_names, importances), key=lambda pair: pair[1])


# ---------------------------------------------------------------------------
# Data for the charts
# ---------------------------------------------------------------------------
def load_comparison_table(include_h=True):
    """Model comparison table written by ml/06_compare_models.py (or None)."""
    folder = "with_H" if include_h else "orbit_only"
    path = os.path.join(RESULTS_FOLDER, folder, "comparison_table.csv")
    try:
        return pd.read_csv(path)
    except OSError:
        return None


def load_ablation_table():
    try:
        return pd.read_csv(os.path.join(RESULTS_FOLDER, "h_ablation.csv"))
    except OSError:
        return None


def load_clean_catalog():
    """
    Cleaned catalog with the engineered columns and the NEO group, built with
    the same steps as ml/common.py: remove H placeholders (99.99) and missing H,
    drop duplicate ids, then add the features. Returns None if the CSV is missing.
    """
    try:
        df = pd.read_csv(CATALOG_FILE, dtype={"neo_reference_id": str})
    except OSError:
        return None
    df = df[df["absolute_magnitude_h"].notna() & (df["absolute_magnitude_h"] < 90)]
    df = df.drop_duplicates(subset="neo_reference_id").copy()
    add_orbit_features(df)
    add_neo_group(df)
    return df.reset_index(drop=True)


if __name__ == "__main__":
    # Self-test: python ml_service.py
    predictor = load_predictor()
    print("Model:", predictor.card["model"], "| trained on", predictor.card["trained_on"])
    print("Test scores:", predictor.card["test_scores"])
    for record_id, record_name in (("2099942", "99942 Apophis"), ("2000433", "433 Eros")):
        info = predictor.lookup(record_id, record_name)
        result = predictor.predict(info["semi_major_axis_au"], info["eccentricity"],
                                   info["inclination_deg"], info["absolute_magnitude_h"])
        print("%-16s NASA flag=%d  model P(hazardous)=%.2f  group=%s"
              % (info["name"], info["nasa_flag"], result["probability"], result["group"]))
