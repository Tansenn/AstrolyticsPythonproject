# Data Sources and Data Dictionary

## Source
| Item | Detail |
|---|---|
| Dataset | NASA NeoWs asteroid catalog (`/neo/rest/v1/neo/browse`) |
| Provider | NASA / JPL Center for Near Earth Object Studies |
| API | https://api.nasa.gov (free key; `DEMO_KEY` is rate limited) |
| Collected with | `tools/ml_dataset_import.py` (resumable, one page per request, progress saved) |
| File | `data/ml_asteroid_catalog.csv` (raw, 43,000 rows, 14 columns) |
| Coverage | 43,000 of about 63,000 catalog objects (**partial crawl**) |
| Processed file | `data/processed/ml_asteroid_catalog_clean.csv` (42,821 rows, 17 columns), made by `ml/00c_eda_seaborn.py` |
| App sample data | `data/asteroids.json`: 15 rounded demonstration records, **not** official NASA data |

The importer can also fetch JPL close-approach data (`https://ssd-api.jpl.nasa.gov/cad.api`). That
table was tested as a feature source and **rejected**: it scored F1 0.97 only because being listed
there already implies the distance condition of the label (data leakage). See `ml/ML_README.md`.

## Data dictionary (raw file)
| Column | Meaning | Used by the model? |
|---|---|---|
| `neo_reference_id`, `designation`, `name`, `name_limited` | Identifiers / labels | No (labels only; used to look an asteroid up) |
| `absolute_magnitude_h` | Brightness at standard distance. Smaller = bigger asteroid | **Yes** |
| `diameter_min_km`, `diameter_max_km` | Calculated from H (correlation 1.0) | No (duplicate of H) |
| `is_potentially_hazardous` | NASA flag: 1 = hazardous. **Target** | Target |
| `is_sentry_object` | NASA risk-monitoring flag, from the same analysis | No (leakage risk) |
| `eccentricity` | Orbit stretch, 0 = circle | Through perihelion/aphelion |
| `semi_major_axis_au` | Average distance from the Sun (AU) | Yes (log) |
| `inclination_deg` | Tilt of the orbit | **Yes** |
| `orbital_period_days` | Orbit time (correlation 0.99 with semi-major axis) | No |
| `data_arc_days` | How long the object was observed | No (observation effect, not orbit) |

## Engineered columns (`ml/features.py`)
`perihelion_au`, `aphelion_au`, `log_semi_major_axis`, `radial_gap_au` (gap between the orbit and
Earth's orbit band, 0 = overlap), `earth_crossing`, `h_le_22` (NASA size rule), `neo_group`
(Atira / Aten / Apollo / Amor / Other).

## Meaning of the target
NASA calls an asteroid *potentially hazardous* when its **MOID** (minimum orbit intersection distance
with Earth) is at most 0.05 AU **and** H is at most 22. This is a classification of the orbit and size.
It is not a statement that an impact will happen.
