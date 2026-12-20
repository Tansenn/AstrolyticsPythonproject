# Problem Definition and Project Extension

## The mid-term application
**Astrolytics Desktop** is a Tkinter application for students and teachers. It stores near-Earth
asteroid records (diameter, speed, miss distance, approach date) in SQLite, supports add / update /
delete / search, a watchlist, NumPy summary statistics, "unusual asteroid" rules, Matplotlib charts,
an animated orbital map and a live NASA NeoWs feed.

## The gap the mid-term app could not fill
The app describes asteroids with **one close approach** (size, speed, miss distance). It cannot say
anything about an asteroid's **orbit**, and the NASA "potentially hazardous" classification is decided
by the orbit and the size, not by a single flyby. A user could look at a record and still not know why
NASA calls an asteroid hazardous or not.

## Final-term problem
> Can the hazardous classification NASA gives to a near-Earth asteroid be predicted from its orbit
> and size alone, and which properties matter most?

This turns the app from a record keeper into a small data-driven tool: it can now explain and
imitate NASA's classification for a selected asteroid or for a new orbit typed by the user.

## Objectives
1. Collect a large public dataset (NASA NeoWs catalog, about 43,000 asteroids) and document it.
2. Clean it and build orbit features (perihelion, aphelion, radial gap to Earth's orbit, size rule).
3. Explore it with statistics and visualizations.
4. Train and compare supervised models, and test an unsupervised method.
5. **Integrate the result into the existing application** (ML Insights window).
6. Interpret the findings and be honest about the limits.

## Analytical questions
| # | Question | Where it is answered |
|---|---|---|
| Q1 | How imbalanced is the hazardous class? | `ml/00_data_cleaning_eda.py`, `ml/00c_eda_seaborn.py` |
| Q2 | How does size (absolute magnitude H) relate to the flag? | `ml/00c_eda_seaborn.py`, Data Insights tab |
| Q3 | Which orbit groups (Atira, Aten, Apollo, Amor) are flagged most often? | `ml/00c_eda_seaborn.py`, Data Insights tab |
| Q4 | Which variables are correlated with each other and with the target? | `ml/00c_eda_seaborn.py` (heatmap) |
| Q5 | Which of five models predicts the flag best, and by which metric? | `ml/01` to `ml/06`, Model Comparison tab |
| Q6 | How much does the size feature H contribute? | `results/h_ablation.csv` |
| Q7 | Do asteroids form natural orbit clusters? | `ml/08_orbit_clusters.py` |

## What is new compared with the mid-term
| Mid-term | Final-term extension |
|---|---|
| 15 sample records, one flyby each | 43,000 catalog objects with orbit data |
| Descriptive statistics, simple rules for "unusual" | Cleaning pipeline, EDA, 5 ML models, clustering |
| Matplotlib charts of the records | Seaborn EDA + live charts from the cleaned catalog |
| No prediction | Trained Random Forest inside the app (Hazard Predictor) |

**Educational tool. Not a hazard warning system.**
