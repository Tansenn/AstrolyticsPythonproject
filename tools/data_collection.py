
import os
import pandas as pd
import matplotlib.pyplot as plt

BASE_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
DATA_FILE = os.path.join(BASE_FOLDER, "data", "asteroids.json")
FIGURE_FOLDER = os.path.join(BASE_FOLDER, "figures", "midterm")


def size_category(diameter):
    
    if diameter < 50:
        return "Small"
    elif diameter <= 300:
        return "Medium"
    else:
        return "Large"


def show_title(text):
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)



show_title("STEP 1: LOAD THE DATASET")


df = pd.read_json(DATA_FILE, dtype={"asteroid_id": str})
print("Source file:", DATA_FILE)
print("Source: sample records for demonstration (NASA NeoWs / JPL style data)")


show_title("STEP 2: FIRST LOOK")

print("First five rows:")
print(df.head().to_string())

print("\nShape (rows, columns):", df.shape)
print("Column names:", list(df.columns))

print("\nDataset information:")
df.info()


show_title("STEP 3: NUMERICAL AND CATEGORICAL ATTRIBUTES")


df["approach_date"] = pd.to_datetime(df["approach_date"], format="%Y-%m-%d")
df["approach_year"] = df["approach_date"].dt.year
df["size_category"] = df["diameter_m"].apply(size_category)


numerical = ["diameter_m", "speed_kms", "miss_distance_km"]
categorical = ["size_category"]

print("Numerical attributes (used for histograms, scatter, box plots):")
for column in numerical:
    print("  -", column, "| type:", df[column].dtype)

print("\nCategorical attributes (used for bar and pie charts):")
for column in categorical:
    print("  -", column, "| values:", sorted(df[column].unique()))

print("\nOther attributes (not used as plot variables):")
print("  - asteroid_id    : unique identifier (text)")
print("  - name           : label for each asteroid (text)")
print("  - approach_date  : date. We use approach_year to see change over time.")
print("  - approach_year  : made from approach_date (number)")

print("\nWhy these columns?")
print("  Numerical   -> shows how big, how fast and how close asteroids are.")
print("  Categorical -> groups asteroids into Small / Medium / Large.")


show_title("STEP 4: DATA QUALITY")

print("Missing values per column:")
print(df.isnull().sum().to_string())

print("\nDuplicate rows:", df.duplicated().sum())
print("Duplicate IDs :", df["asteroid_id"].duplicated().sum())

print("\nValues that are zero or negative in numerical columns:")
for column in numerical:
    print("  ", column, ":", (df[column] <= 0).sum())


print("\nUnusual values (more than 1.5 standard deviations above the mean):")
unusual_ids = set()
for column in ["diameter_m", "speed_kms"]:
    limit = df[column].mean() + 1.5 * df[column].std(ddof=0)
    rows = df[df[column] > limit]
    for _, row in rows.iterrows():
        print("  ", column, "->", row["name"], "=", row[column],
              "(limit", round(limit, 1), ")")
        unusual_ids.add(row["asteroid_id"])


suspicious = df[df["speed_kms"] > 100]
if len(suspicious) > 0:
    print("\nWARNING: speed above 100 km/s is not realistic for this dataset.")
    print("Check these rows (they may be test entries):")
    print(suspicious[["asteroid_id", "name", "speed_kms"]].to_string())

    clean = df.drop(suspicious.index)
    print("\nAverage speed with these rows   :", round(df["speed_kms"].mean(), 2), "km/s")
    print("Average speed without these rows:", round(clean["speed_kms"].mean(), 2), "km/s")
else:
    clean = df


show_title("STEP 5: SUMMARY STATISTICS")

print("Numerical columns:")
print(df[numerical].describe().round(2).to_string())

print("\nAsteroids in each size category:")
print(df["size_category"].value_counts().to_string())

print("\nAsteroids per approach year:")
print(df["approach_year"].value_counts().sort_index().to_string())

print("\nCorrelation between numerical columns:")
print(df[numerical].corr().round(2).to_string())


show_title("STEP 6: SUBPLOTS")

os.makedirs(FIGURE_FOLDER, exist_ok=True)
size_order = ["Small", "Medium", "Large"]

size_counts = clean["size_category"].value_counts().reindex(size_order, fill_value=0)


fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))

ax[0].hist(clean["speed_kms"], bins=8, color="steelblue", edgecolor="white")
ax[0].set_title("Speed of asteroids")
ax[0].set_xlabel("Speed (km/s)")
ax[0].set_ylabel("Number of asteroids")

ax[1].pie(size_counts, labels=size_order, autopct="%1.1f%%",
          colors=["#9ecae1", "#4292c6", "#08519c"])
ax[1].set_title("Asteroids by size category")

plt.tight_layout()
plt.savefig(os.path.join(FIGURE_FOLDER, "figure1_histogram_pie.png"), dpi=150)
print("Saved figure1_histogram_pie.png")

# --- Figure 2: overview of all attributes (2 rows, 2 columns) ---
fig, ax = plt.subplots(2, 2, figsize=(11, 8))

# Top left: bar chart of the categorical column
ax[0, 0].bar(size_order, size_counts.values, color="steelblue")
ax[0, 0].set_title("Count by size category")
ax[0, 0].set_ylabel("Number of asteroids")

# Top right: histogram of diameter (log scale because sizes differ a lot)
ax[0, 1].hist(clean["diameter_m"], bins=10, color="seagreen", edgecolor="white")
ax[0, 1].set_yscale("log")
ax[0, 1].set_title("Diameter (log scale on y axis)")
ax[0, 1].set_xlabel("Diameter (m)")
ax[0, 1].set_ylabel("Number of asteroids")

# Bottom left: scatter of speed and miss distance
ax[1, 0].scatter(clean["speed_kms"], clean["miss_distance_km"], color="darkorange")
ax[1, 0].set_yscale("log")
ax[1, 0].set_title("Speed and miss distance")
ax[1, 0].set_xlabel("Speed (km/s)")
ax[1, 0].set_ylabel("Miss distance (km, log scale)")

# Bottom right: asteroids per approach year
per_year = clean["approach_year"].value_counts().sort_index()
ax[1, 1].bar(per_year.index.astype(str), per_year.values, color="purple")
ax[1, 1].set_title("Asteroids per approach year")
ax[1, 1].set_xlabel("Year")
ax[1, 1].set_ylabel("Number of asteroids")
ax[1, 1].tick_params(axis="x", rotation=60)

plt.tight_layout()
plt.savefig(os.path.join(FIGURE_FOLDER, "figure2_overview.png"), dpi=150)
print("Saved figure2_overview.png")

print("\nFigures are in the 'figures' folder.")
print("All plots use the dataset without the suspicious rows from Step 4.")
plt.show()
