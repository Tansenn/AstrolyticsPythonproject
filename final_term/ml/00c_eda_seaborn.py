"""
00c_eda_seaborn.py  -  deeper Exploratory Data Analysis (EDA) with Seaborn.

Run:  python 00c_eda_seaborn.py          (add --show to open the pictures)

Answers these analytical questions (see docs/PROBLEM_DEFINITION.md):
    Q1  How imbalanced is the hazardous class?
    Q2  How does size (absolute magnitude H) relate to the hazard flag?
    Q3  Which orbit types (Atira / Aten / Apollo / Amor) are hazardous most often?
    Q4  Which numeric columns are correlated with each other and with the target?

Outputs
    results/eda/data_understanding.txt      structure, dtypes, statistics, quality
    results/eda/eda_distributions.png       histograms / KDE by class
    results/eda/eda_neo_groups.png          hazard rate per NEO group
    results/eda/eda_orbit_scatter.png       semi-major axis vs eccentricity
    results/eda/eda_correlation.png         correlation heatmap
    results/eda/neo_group_summary.csv       table behind the NEO group picture
    ../data/processed/ml_asteroid_catalog_clean.csv   the PROCESSED dataset
"""

import io
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from common import DATA_FILE, PROJECT_FOLDER, RESULTS_FOLDER, TARGET, clean_data, finish_figure
from features import add_neo_group

sns.set_theme(style="whitegrid", context="notebook")
PALETTE = {0: "#4682b4", 1: "#b22222"}
LABELS = {0: "not hazardous", 1: "hazardous"}

out = os.path.join(RESULTS_FOLDER, "eda")
os.makedirs(out, exist_ok=True)

raw = pd.read_csv(DATA_FILE)
df = add_neo_group(clean_data(raw))
df["hazard_label"] = df[TARGET].map(LABELS)

# ---------------------------------------------------------------------------
# DATA UNDERSTANDING report (structure, types, statistics, quality)
# ---------------------------------------------------------------------------
buffer = io.StringIO()
raw.info(buf=buffer)
report = []
report.append("DATA UNDERSTANDING - NASA NeoWs asteroid catalog\n" + "=" * 60)
report.append("File: data/ml_asteroid_catalog.csv")
report.append("Rows x columns (raw): %d x %d" % raw.shape)
report.append("Rows after cleaning : %d" % len(df))
report.append("\nSTRUCTURE AND DATA TYPES\n" + buffer.getvalue())
report.append("BASIC STATISTICS (raw numeric columns)\n"
              + raw.describe().round(3).T.to_string())
report.append("\nMISSING VALUES PER COLUMN (raw)\n" + raw.isnull().sum().to_string())
report.append("\nDUPLICATES (raw): rows=%d, asteroid ids=%d"
              % (raw.duplicated().sum(), raw["neo_reference_id"].duplicated().sum()))
report.append("\nTARGET BALANCE (cleaned)\n" + df[TARGET].value_counts().to_string()
              + "\nHazardous share: %.2f%%" % (100 * df[TARGET].mean()))
report.append("\nNEO GROUPS (cleaned)\n" + df["neo_group"].value_counts().to_string())
text = "\n".join(report)
with open(os.path.join(out, "data_understanding.txt"), "w", encoding="utf-8") as file:
    file.write(text)
print(text)

# ---------------------------------------------------------------------------
# Q2: distributions by class
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(12, 8))
sns.histplot(data=df, x="absolute_magnitude_h", hue="hazard_label", bins=40,
             stat="density", common_norm=False, element="step",
             palette={"not hazardous": PALETTE[0], "hazardous": PALETTE[1]}, ax=ax[0, 0])
ax[0, 0].axvline(22, color="black", linestyle="--", linewidth=1)
ax[0, 0].set_title("Absolute magnitude H (dashed = 22, NASA size rule)")
ax[0, 0].set_xlabel("H (smaller = bigger asteroid)")

sns.boxplot(data=df, x="hazard_label", y="inclination_deg", hue="hazard_label",
            palette={"not hazardous": PALETTE[0], "hazardous": PALETTE[1]},
            legend=False, ax=ax[0, 1], order=["not hazardous", "hazardous"])
ax[0, 1].set_title("Inclination by class")
ax[0, 1].set_xlabel("")
ax[0, 1].set_ylabel("Inclination (degrees)")

sns.kdeplot(data=df[df["perihelion_au"] < 1.5], x="perihelion_au", hue="hazard_label",
            common_norm=False, fill=True, alpha=0.35,
            palette={"not hazardous": PALETTE[0], "hazardous": PALETTE[1]}, ax=ax[1, 0])
ax[1, 0].set_title("Perihelion distance (closest point to the Sun)")
ax[1, 0].set_xlabel("Perihelion (AU), shown below 1.5 AU")

sns.kdeplot(data=df, x="eccentricity", hue="hazard_label", common_norm=False,
            fill=True, alpha=0.35,
            palette={"not hazardous": PALETTE[0], "hazardous": PALETTE[1]}, ax=ax[1, 1])
ax[1, 1].set_title("Eccentricity")
plt.tight_layout()
finish_figure(fig, os.path.join(out, "eda_distributions.png"))

# ---------------------------------------------------------------------------
# Q3: NEO groups
# ---------------------------------------------------------------------------
summary = (df.groupby("neo_group")[TARGET]
           .agg(asteroids="count", hazardous="sum", hazard_rate="mean")
           .reindex(["Atira", "Aten", "Apollo", "Amor", "Other"]).dropna())
summary["hazard_rate"] = (100 * summary["hazard_rate"]).round(2)
summary.to_csv(os.path.join(out, "neo_group_summary.csv"))
print("\nHAZARD RATE PER NEO GROUP (%)\n" + summary.to_string())

fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
sns.barplot(x=summary.index, y=summary["asteroids"], color="#4682b4", ax=ax[0])
ax[0].set_title("Asteroids per NEO group")
ax[0].set_ylabel("Number of asteroids")
ax[0].set_xlabel("")
sns.barplot(x=summary.index, y=summary["hazard_rate"], color="#b22222", ax=ax[1])
ax[1].set_title("Hazardous share per NEO group (%)")
ax[1].set_ylabel("% flagged hazardous")
ax[1].set_xlabel("")
for axis in ax:
    for bar in axis.patches:
        axis.annotate("%g" % round(bar.get_height(), 1),
                      (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                      ha="center", va="bottom", fontsize=9)
plt.tight_layout()
finish_figure(fig, os.path.join(out, "eda_neo_groups.png"))

# ---------------------------------------------------------------------------
# Orbit scatter
# ---------------------------------------------------------------------------
sample = df[df["semi_major_axis_au"] < 4].sample(min(15000, len(df)), random_state=42)
fig, ax = plt.subplots(figsize=(8, 6))
sns.scatterplot(data=sample.sort_values(TARGET), x="semi_major_axis_au", y="eccentricity",
                hue="hazard_label", s=9, alpha=0.5, linewidth=0,
                palette={"not hazardous": PALETTE[0], "hazardous": PALETTE[1]}, ax=ax)
ax.set_title("Orbit shape: semi-major axis vs eccentricity (a < 4 AU)")
ax.set_xlabel("Semi-major axis (AU)")
ax.set_ylabel("Eccentricity")
plt.tight_layout()
finish_figure(fig, os.path.join(out, "eda_orbit_scatter.png"))

# ---------------------------------------------------------------------------
# Q4: correlation heatmap
# ---------------------------------------------------------------------------
cols = ["absolute_magnitude_h", "eccentricity", "inclination_deg", "semi_major_axis_au",
        "perihelion_au", "aphelion_au", "radial_gap_au", "orbital_period_days",
        "data_arc_days", TARGET]
corr = df[cols].corr(method="spearman")
fig, ax = plt.subplots(figsize=(9, 7.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True,
            cbar_kws={"shrink": 0.8}, ax=ax)
ax.set_title("Spearman correlation (rank based, robust to extreme orbits)")
plt.tight_layout()
finish_figure(fig, os.path.join(out, "eda_correlation.png"))
print("\nCorrelation with the target (Spearman):\n"
      + corr[TARGET].drop(TARGET).sort_values().round(3).to_string())

# ---------------------------------------------------------------------------
# Processed dataset (required by the submission rules)
# ---------------------------------------------------------------------------
processed_dir = os.path.join(PROJECT_FOLDER, "data", "processed")
os.makedirs(processed_dir, exist_ok=True)
keep = ["neo_reference_id", "designation", "name", TARGET, "neo_group",
        "absolute_magnitude_h", "h_le_22", "eccentricity", "inclination_deg",
        "semi_major_axis_au", "log_semi_major_axis", "perihelion_au", "aphelion_au",
        "radial_gap_au", "earth_crossing", "orbital_period_days", "data_arc_days"]
processed_path = os.path.join(processed_dir, "ml_asteroid_catalog_clean.csv")
df[keep].to_csv(processed_path, index=False)
print("\nProcessed dataset saved:", processed_path, "(%d rows, %d columns)" % (len(df), len(keep)))
