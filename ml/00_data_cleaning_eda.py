"""
00_data_cleaning_eda.py  -  look at the data, clean it, explain every step.

Run:  python 00_data_cleaning_eda.py          (add --show to open the picture)
Output: printed report + pictures in results/eda/

Use this file to answer: "What is in your dataset and what did you clean?"
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

from common import DATA_FILE, RESULTS_FOLDER, TARGET, clean_data, finish_figure

out = os.path.join(RESULTS_FOLDER, "eda")
os.makedirs(out, exist_ok=True)

raw = pd.read_csv(DATA_FILE)

print("=" * 70)
print("STEP 1: RAW DATA")
print("=" * 70)
print("Shape (rows, columns):", raw.shape)
print("\nMissing values per column:")
print(raw.isnull().sum().to_string())
print("\nDuplicate rows:", raw.duplicated().sum())
print("Duplicate asteroid IDs:", raw["neo_reference_id"].duplicated().sum())

print("\nTarget (is_potentially_hazardous):")
counts = raw[TARGET].value_counts()
print(counts.to_string())
print("Hazardous share: %.2f%%  -> CLASSES ARE IMBALANCED" % (100 * raw[TARGET].mean()))
print("A model that always says 'not hazardous' gets %.1f%% accuracy,"
      % (100 * (1 - raw[TARGET].mean())))
print("so we judge models by F1 of the hazardous class, not by accuracy.")

print("\n" + "=" * 70)
print("STEP 2: PROBLEMS FOUND AND HOW WE FIX THEM")
print("=" * 70)
print("- absolute_magnitude_h = 99.99 is a placeholder (168 rows) -> removed")
print("- absolute_magnitude_h missing (11 rows)                    -> removed")
print("- name_limited is 99.6% empty                               -> not used")
print("- neo_reference_id, designation, name are only labels       -> not used")
print("- diameter_min/max_km are calculated from H (correlation 1.0)-> not used")
print("- orbital_period_days ~ semi_major_axis (correlation 0.99)   -> not used")
print("- is_sentry_object is a NASA risk flag from the same analysis -> tested, not allowed")
print("- data_arc_days measures how long it was observed, not the orbit -> tested, not allowed")
print("- semi-major axis reaches 2946 AU (extreme)                 -> log transform tested")
print("- NEW features built in common.py: perihelion, aphelion, radial_gap_au, ...")
print("- WHICH of them the models use is decided by 00b_preprocessing_experiments.py")

print("\n" + "=" * 70)
print("STEP 3: CLEANED DATA")
print("=" * 70)
df = clean_data(raw, verbose=True)
print("\nFeature summary after cleaning:")
cols = ["absolute_magnitude_h", "eccentricity", "inclination_deg",
        "perihelion_au", "log_semi_major_axis"]
print(df[cols].describe().round(3).to_string())

print("\nCorrelation of each feature with the target:")
print(df[cols + [TARGET]].corr()[TARGET].drop(TARGET).round(3).to_string())

# ---- pictures ---------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ax[0].bar(["not hazardous", "hazardous"], counts.sort_index().values,
          color=["steelblue", "firebrick"])
ax[0].set_title("Class balance (imbalanced)")
ax[0].set_ylabel("Number of asteroids")

for label, color in [(0, "steelblue"), (1, "firebrick")]:
    ax[1].hist(df[df[TARGET] == label]["absolute_magnitude_h"], bins=40,
               alpha=0.6, color=color, density=True,
               label="hazardous" if label else "not hazardous")
ax[1].axvline(22, color="black", linestyle="--")
ax[1].set_title("Absolute magnitude H (dashed = 22)")
ax[1].set_xlabel("H  (smaller = bigger asteroid)")
ax[1].legend()

ax[2].scatter(df["perihelion_au"], df["eccentricity"], s=2, alpha=0.3,
              c=df[TARGET].map({0: "steelblue", 1: "firebrick"}))
ax[2].set_title("Perihelion vs eccentricity (red = hazardous)")
ax[2].set_xlabel("Perihelion (AU)")
ax[2].set_ylabel("Eccentricity")
ax[2].set_xlim(0, 2)

plt.tight_layout()
finish_figure(fig, os.path.join(out, "eda_overview.png"))
print("\nSaved picture:", os.path.join(out, "eda_overview.png"))
