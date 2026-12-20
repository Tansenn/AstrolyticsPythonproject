"""
08_orbit_clusters.py  -  UNSUPERVISED learning: do asteroids form natural orbit groups?

Run:  python 08_orbit_clusters.py          (add --show to open the pictures)

K-Means gets ONLY orbit shape (semi-major axis, eccentricity, inclination) and
never sees the hazard label or the NEO group names. Afterwards we compare the
clusters with the textbook NEO groups (Atira/Aten/Apollo/Amor) and with the
hazard rate. k is chosen by the best silhouette score. A low agreement (Adjusted Rand
index near 0) means the classic groups, which are defined relative to Earth's
orbit, are not the same thing as the natural clusters of orbit shape.

Outputs: results/clusters/cluster_summary.csv, cluster_vs_group.csv,
         cluster_elbow_silhouette.png, cluster_map.png
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import RobustScaler

from common import DATA_FILE, RESULTS_FOLDER, TARGET, clean_data, finish_figure
from features import add_neo_group

sns.set_theme(style="whitegrid")
out = os.path.join(RESULTS_FOLDER, "clusters")
os.makedirs(out, exist_ok=True)

df = add_neo_group(clean_data(pd.read_csv(DATA_FILE)))
# keep the main belt of near-Earth orbits; a handful of comet-like orbits (a > 10 AU)
# would otherwise dominate the distance calculation
df = df[df["semi_major_axis_au"] < 10].reset_index(drop=True)
X = df[["log_semi_major_axis", "eccentricity", "inclination_deg"]]
X_scaled = RobustScaler().fit_transform(X)

# ---- choose k: inertia (elbow) and silhouette -------------------------------
ks = range(2, 9)
inertia, silhouette = [], []
rng = np.random.RandomState(42)
subset = rng.choice(len(X_scaled), size=min(8000, len(X_scaled)), replace=False)
for k in ks:
    model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_scaled)
    inertia.append(model.inertia_)
    silhouette.append(silhouette_score(X_scaled[subset], model.labels_[subset]))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(list(ks), inertia, marker="o")
ax[0].set_title("Elbow: inertia vs k")
ax[0].set_xlabel("k")
ax[1].plot(list(ks), silhouette, marker="o", color="darkorange")
ax[1].set_title("Silhouette score vs k (higher = better separated)")
ax[1].set_xlabel("k")
plt.tight_layout()
finish_figure(fig, os.path.join(out, "cluster_elbow_silhouette.png"))

K = list(ks)[int(np.argmax(silhouette))]   # k with the best silhouette score (data-driven choice)
model = KMeans(n_clusters=K, n_init=10, random_state=42).fit(X_scaled)
df["cluster"] = model.labels_
print("Silhouette by k:", {k: round(v, 3) for k, v in zip(ks, silhouette)})
print("Chosen k =", K, "(best silhouette = %.3f)" % max(silhouette))

summary = df.groupby("cluster").agg(
    asteroids=("cluster", "size"),
    mean_a_au=("semi_major_axis_au", "mean"),
    mean_ecc=("eccentricity", "mean"),
    mean_incl_deg=("inclination_deg", "mean"),
    mean_H=("absolute_magnitude_h", "mean"),
    hazard_rate_pct=(TARGET, lambda s: 100 * s.mean()),
).round(3)
summary.to_csv(os.path.join(out, "cluster_summary.csv"))
print("\nCLUSTER PROFILES\n" + summary.to_string())

cross = pd.crosstab(df["cluster"], df["neo_group"])
cross.to_csv(os.path.join(out, "cluster_vs_group.csv"))
print("\nCLUSTERS vs NEO GROUPS (counts)\n" + cross.to_string())
ari = adjusted_rand_score(df["neo_group"], df["cluster"])
print("\nAdjusted Rand index (clusters vs NEO groups): %.3f  (1 = identical, 0 = random)" % ari)

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
sns.scatterplot(data=df.sample(min(12000, len(df)), random_state=1), x="semi_major_axis_au",
                y="eccentricity", hue="cluster", palette="tab10", s=8, linewidth=0,
                alpha=0.6, ax=ax[0])
ax[0].set_title("K-Means clusters (k=%d)" % K)
ax[0].set_xlim(0, 4)
sns.heatmap(cross, annot=True, fmt="d", cmap="Blues", ax=ax[1])
ax[1].set_title("Clusters vs classic NEO groups (ARI = %.2f)" % ari)
plt.tight_layout()
finish_figure(fig, os.path.join(out, "cluster_map.png"))
