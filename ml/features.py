
import numpy as np
import pandas as pd

# Earth's orbit runs from 0.983 AU to 1.017 AU from the Sun.
EARTH_PERIHELION = 0.9833
EARTH_APHELION = 1.0167

# Columns computed FROM the absolute magnitude H.
H_DERIVED = ["absolute_magnitude_h", "h_le_22"]


def add_orbit_features(df):
    """
    Add the engineered columns to a table that has the columns
    semi_major_axis_au, eccentricity, inclination_deg, absolute_magnitude_h.
    Returns the same table (modified in place) for convenience.
    """
    a = df["semi_major_axis_au"]
    e = df["eccentricity"]
    q = a * (1 - e)                       # perihelion: closest point to the Sun
    big_q = a * (1 + e)                   # aphelion:   farthest point from the Sun
    df["perihelion_au"] = q
    df["aphelion_au"] = big_q
    df["log_aphelion_au"] = np.log1p(big_q)
    df["log_semi_major_axis"] = np.log1p(a)          # shrinks extreme orbits
    df["clip_log_semi_major_axis"] = np.log1p(a.clip(upper=3.1))  # 3.1 AU = 99th percentile
    # If the asteroid's orbit never reaches Earth's orbit band, this is the
    # radial gap (0 = the orbits overlap). Cheap stand-in for NASA's MOID.
    df["radial_gap_au"] = np.maximum.reduce(
        [q - EARTH_APHELION, EARTH_PERIHELION - big_q, np.zeros(len(df))])
    df["earth_crossing"] = (df["radial_gap_au"] == 0).astype(int)
    df["h_le_22"] = (df["absolute_magnitude_h"] <= 22).astype(int)  # NASA size rule
    return df


def neo_group(a, e):
    """
    Classic NEO orbit class from semi-major axis a (AU) and eccentricity e.
        Atira : orbit entirely inside Earth's orbit  (aphelion Q < 0.983)
        Aten  : a < 1 and Q >= 0.983   (Earth-crossing, mostly inside)
        Apollo: a >= 1 and q <= 1.017  (Earth-crossing, mostly outside)
        Amor  : 1.017 < q < 1.3        (approaches Earth, does not cross)
        Other : anything else
    """
    q = a * (1 - e)
    big_q = a * (1 + e)
    if big_q < EARTH_PERIHELION:
        return "Atira"
    if a < 1.0 and big_q >= EARTH_PERIHELION:
        return "Aten"
    if a >= 1.0 and q <= EARTH_APHELION:
        return "Apollo"
    if EARTH_APHELION < q < 1.3:
        return "Amor"
    return "Other"


def add_neo_group(df):
    """Add a 'neo_group' column (vectorised version of neo_group())."""
    a = df["semi_major_axis_au"]
    e = df["eccentricity"]
    q = a * (1 - e)
    big_q = a * (1 + e)
    conditions = [
        big_q < EARTH_PERIHELION,
        (a < 1.0) & (big_q >= EARTH_PERIHELION),
        (a >= 1.0) & (q <= EARTH_APHELION),
        (q > EARTH_APHELION) & (q < 1.3),
    ]
    df["neo_group"] = np.select(conditions, ["Atira", "Aten", "Apollo", "Amor"],
                                default="Other")
    return df


def features_from_elements(semi_major_axis_au, eccentricity, inclination_deg,
                           absolute_magnitude_h, feature_names):
    """
    Build the one-row table a trained model expects, from four raw numbers
    typed by the user. `feature_names` is the list saved with the model.
    """
    row = pd.DataFrame([{
        "semi_major_axis_au": float(semi_major_axis_au),
        "eccentricity": float(eccentricity),
        "inclination_deg": float(inclination_deg),
        "absolute_magnitude_h": float(absolute_magnitude_h),
    }])
    add_orbit_features(row)
    return row[list(feature_names)]
