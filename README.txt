ASTROLYTICS DESKTOP
Near-Earth Asteroid Records - CSC 4162 Programming in Python (Midterm Project)
=============================================================================

WHAT IT IS
Astrolytics Desktop is a small desktop app for students and teachers.
You can keep asteroid records, search them, follow a watchlist, and see
simple summaries, size counts and unusual asteroids on a solar system map.

IMPORTANT: This is an EDUCATIONAL tool. It is NOT a hazard warning system.
Do not use it to judge if an asteroid is dangerous.

The map in the window is a simple picture, not a real orbit simulation.
The angle of each dot comes from the approach date and the distance from
the sun comes from the miss distance. It is not to scale.


HOW TO RUN
1. Install Python 3 (3.8 or newer).
2. On Windows, double-click setup.bat. It installs the Python packages and
   starts the app. The first launch automatically creates data/astrolytics.db
   and imports the sample JSON records and watchlist into it.
   On other systems, install packages and run the app with:
       python -m pip install -r requirements.txt
       python main.py
   (On some computers use:  python3 main.py)

Tkinter comes with Python on Windows and macOS. On Linux, if Tkinter is
missing:  sudo apt install python3-tk

The SQLite database is local to this checkout and is ignored by Git. Each
teammate gets their own database on first launch; it is not a shared database.


FILES
main.py          Starts the program and builds the Tkinter window
asteroid.py      Asteroid class (one record)
manager.py       AsteroidManager class (add, search, update, delete,
                 watchlist, SQLite setup, load and save)
nasa_api.py      NASA NeoWs client and response validation
ml_dataset_import.py  Resumable JPL/NASA historical ML data importer
import_ml_dataset.bat Windows launcher for the ML data importer
analysis.py      NumPy statistics, unusual asteroids, size counts
validation.py    Checks what the user types
data/astrolytics.db   Local SQLite database, created automatically
data/asteroids.json   Initial/sample records imported into a new database
data/watchlist.json   Initial watchlist imported into a new database
README.txt       This file

Libraries used: Tkinter, NumPy, Pandas, Matplotlib, and the standard library
(including SQLite, json, datetime, math, and os).


HOW TO USE
- Add:     Fill the form on the right and click Add. A wrong value shows
           a message and you can fix it and try again.
- Update:  Click a row (it fills the form and locks the Asteroid ID),
           change the values, click Update. The ID cannot be changed.
- Clear:   Empties the form and unlocks the ID field.
- Delete:  Click a row, click Delete, then confirm with Yes.
- Search:  Type part of a name or ID and click Search.
           Click Search with an empty box to show all records again.
- Add to Watchlist: Click a row, then click this button.
- View Watchlist:   Opens a window with the watched asteroids.
           You can remove one from there.
- Show Summary:     Average, minimum, maximum, median and standard
           deviation for diameter, speed and miss distance, plus the
           number of asteroids in each size category.
- Show Unusual Asteroids: Lists asteroids that look different from the rest,
           with the reason in plain words.
- NASA Next 7 Days: Fetches upcoming close approaches from NASA NeoWs and
           merges them into the local database without removing other records.
- Save:    Saves everything. The program also saves automatically after
           every add, update, delete and watchlist change.

You can also click a dot on the map to select that asteroid in the table.
A dot gets a ring when the asteroid is on your watchlist.
The orbital map animates the planets and asteroid dots. It is still an
illustration, not a real orbit simulation.

Size categories:  Small = under 50 m, Medium = 50 to 300 m, Large = over 300 m

Unusual asteroid rules:
  - speed is more than 1.5 standard deviations above the average, OR
  - diameter is more than 1.5 standard deviations above the average, OR
  - miss distance is below 0.05 of the average (5 percent of the average)
Standard deviation here is the population standard deviation (np.std).


SAMPLE DATA - PLEASE READ
The 15 records in data/asteroids.json are SAMPLE RECORDS FOR DEMONSTRATION.
They are based on well-known near-Earth asteroids, but the numbers are
rounded or approximate, and some IDs are only example labels.
They are NOT official NASA data. Do not use them for real science.
The JSON files are imported only when a new database is created. After that,
the app reads and saves records in data/astrolytics.db.


NASA NEOWS LIVE DATA
- Click NASA NEXT 7 DAYS to fetch close approaches for today through the
  following six days. The app does not contact NASA automatically at startup.
- For regular use, get a free personal key at https://api.nasa.gov and put
  it in the project-root .env file:
      NASA_API_KEY=your-key
  The app reads this file when making a NASA API request. An environment
  variable named NASA_API_KEY takes precedence if it is already set.
- The .env file is ignored by Git and must not be committed. If no key is set,
  the app falls back to NASA's DEMO_KEY, which has a lower request limit.
- NASA records are merged into the local database. A matching asteroid ID is
  updated with the latest NASA values; other local records and watchlist items
  remain. The app reports request and data errors instead of replacing data.
- NASA's shared demo key may be rate-limited. Use a personal key if requests
  fail because of the service limit.

ML DATASET IMPORT
- Run `python ml_dataset_import.py` or double-click import_ml_dataset.bat.
- The importer fetches Earth NEO close approaches from JPL CAD from
  1900 through the current date (up to 0.05 AU), and the NASA NeoWs catalog
  with asteroid properties and hazard/Sentry flags.
- Data goes into separate `ml_close_approaches` and `ml_asteroid_catalog`
  SQLite tables. Existing app records and watchlist are not changed.
- The joined training export is `data/ml_training_dataset.csv`. It has one
  row per JPL close approach, with NASA catalog columns joined by designation.
  `data/ml_jpl_close_approaches.csv` and `data/ml_asteroid_catalog.csv` are
  also exported separately. Missing NASA matches remain blank, not fabricated.
- As of 2026-12-13, the JPL query returned 33,965 encounters and the NASA
  catalog had 63,331 objects across 3,167 pages; counts change over time.
  The NASA key limit is respected by spacing catalog requests. A full catalog
  import may take several hours. The importer saves progress after every page;
  run it again after interruption to resume. It asks before starting the long
  NASA crawl.
- Generated ML CSV files and the local database are ignored by Git. Use
  `python ml_dataset_import.py --jpl-only` to export JPL data without the
  long NASA catalog crawl. Use `--refresh` to clear only the ML dataset and
  start over; app records and watchlist remain untouched.
- The NASA hazardous flag is an asteroid-level catalog classification, not a
  measured outcome for each close approach. Choose and validate the ML target
  and train/test split before model training to avoid data leakage.

How to prepare initial data before the first launch:
  1. Make a COPY of data/asteroids.json first (a backup).
  2. Open data/asteroids.json in a text editor. Keep the same format:

       [
         {
           "asteroid_id": "2099942",
           "name": "99942 Apophis",
           "diameter_m": 340.0,
           "speed_kms": 7.42,
           "miss_distance_km": 38000.0,
           "approach_date": "2029-04-13"
         }
       ]

  3. Rules: the ID and the name are text in quotes. The three numbers have
     NO quotes and must be greater than 0. The date is "YYYY-MM-DD".
     Every ID must be different.
  4. Save the file before the first launch, or before creating a new local
     database. Existing databases do not re-import changes from JSON.
  5. If a record is wrong, the program shows a message and skips that record.
     If the whole file is broken, the new database starts empty and the
     original JSON file remains unchanged.

The watchlist file only holds a list of IDs, for example:
       ["2099942", "2000433"]
If an ID in the watchlist is not found, the program ignores it.


DATA FILES AND ERRORS
- Records and watchlist changes are saved in data/astrolytics.db.
- On the first launch, existing JSON files are validated and imported once.
- If an initial JSON file is missing or broken, the app shows a message and
  imports any valid records it can; the database is still created.
- The database is local and is not pushed to Git. Teammates have separate
  local copies and their own watchlists.

TROUBLESHOOTING
- Missing Python packages    -> run:  python -m pip install -r requirements.txt
- "No module named tkinter"    -> on Linux run:  sudo apt install python3-tk
- The table is empty           -> check the startup message, or add a record.
- Wrong records are skipped    -> read the message shown at startup.
