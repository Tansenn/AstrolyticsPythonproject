
import json
import os
import sqlite3
from contextlib import closing

from .asteroid import Asteroid
from . import validation


SIZE_CATEGORIES = ("Small", "Medium", "Large")
FIELD_NAMES = ["asteroid_id", "name", "diameter_m", "speed_kms",
               "miss_distance_km", "approach_date"]


class AsteroidManager:
    def __init__(self, database_file, seed_data_file, seed_watchlist_file):
        self.database_file = database_file
        self.seed_data_file = seed_data_file
        self.seed_watchlist_file = seed_watchlist_file
        self.asteroids = []        
        self.ids = set()           
        self.watchlist = {}        

    def find_by_id(self, asteroid_id):
       
        asteroid_id = str(asteroid_id).strip()
        for asteroid in self.asteroids:
            if asteroid.asteroid_id == asteroid_id:
                return asteroid
        return None

    def add_asteroid(self, asteroid_id, name, diameter, speed, miss_distance, date):
       
        ok, result = validation.validate_asteroid(
            asteroid_id, name, diameter, speed, miss_distance, date, self.ids)
        if not ok:
            return False, result

        new_asteroid = Asteroid.from_dict(result)
        self.asteroids.append(new_asteroid)
        self.ids.add(new_asteroid.asteroid_id)

        saved, message = self.save_data()
        if not saved:
            return True, "Asteroid added in memory, but saving failed.\n" + message
        return True, "Asteroid added and saved."

    def view_all(self):
        
        return list(self.asteroids)

    def search(self, text):
        
        text = str(text).strip().lower()
        if text == "":
            return self.view_all()

        matches = []
        for asteroid in self.asteroids:
            if text in asteroid.name.lower() or text in str(asteroid.asteroid_id).lower():
                matches.append(asteroid)
        return matches

    def update_asteroid(self, asteroid_id, name, diameter, speed, miss_distance, date):
       
        asteroid = self.find_by_id(asteroid_id)
        if asteroid is None:
            return False, "Record not found. Nothing was updated."

        ok, result = validation.validate_asteroid(
            asteroid.asteroid_id, name, diameter, speed, miss_distance, date,
            self.ids, check_duplicate=False)
        if not ok:
            return False, result

        asteroid.name = result["name"]
        asteroid.diameter_m = result["diameter_m"]
        asteroid.speed_kms = result["speed_kms"]
        asteroid.miss_distance_km = result["miss_distance_km"]
        asteroid.approach_date = result["approach_date"]

        if asteroid.asteroid_id in self.watchlist:
            self.watchlist[asteroid.asteroid_id] = asteroid.name

        saved, message = self.save_data()
        if not saved:
            return True, "Asteroid updated in memory, but saving failed.\n" + message
        return True, "Asteroid updated and saved."

    def delete_asteroid(self, asteroid_id):
        asteroid = self.find_by_id(asteroid_id)
        if asteroid is None:
            return False, "Record not found. Nothing was deleted."

        self.asteroids.remove(asteroid)
        self.ids.discard(asteroid.asteroid_id)
        if asteroid.asteroid_id in self.watchlist:
            del self.watchlist[asteroid.asteroid_id]

        saved, message = self.save_data()
        if not saved:
            return True, "Asteroid deleted in memory, but saving failed.\n" + message
        return True, "Asteroid deleted and saved."

    def add_to_watchlist(self, asteroid_id):
        asteroid = self.find_by_id(asteroid_id)
        if asteroid is None:
            return False, "Record not found."

        if asteroid.asteroid_id in self.watchlist:
            return False, asteroid.name + " is already in the watchlist."

        self.watchlist[asteroid.asteroid_id] = asteroid.name
        saved, message = self.save_data()
        if not saved:
            return True, "Added to watchlist in memory, but saving failed.\n" + message
        return True, asteroid.name + " added to the watchlist."

    def remove_from_watchlist(self, asteroid_id):
        asteroid = self.find_by_id(asteroid_id)
        if asteroid is None:
            return False, "Record not found."

        if asteroid.asteroid_id not in self.watchlist:
            return False, asteroid.name + " is not in the watchlist."

        del self.watchlist[asteroid.asteroid_id]
        saved, message = self.save_data()
        if not saved:
            return True, "Removed from watchlist in memory, but saving failed.\n" + message
        return True, asteroid.name + " removed from the watchlist."

    def view_watchlist(self):
       
        watched = []
        for asteroid_id in self.watchlist:
            asteroid = self.find_by_id(asteroid_id)
            if asteroid is not None:
                watched.append(asteroid)
        return watched

    def merge_asteroids(self, records):
        current_asteroids = list(self.asteroids)
        current_ids = set(self.ids)
        current_watchlist = dict(self.watchlist)
        asteroid_indexes = {
            asteroid.asteroid_id: index
            for index, asteroid in enumerate(self.asteroids)
        }
        updated_asteroids = list(self.asteroids)
        updated_watchlist = dict(self.watchlist)
        seen_ids = set()
        added = 0
        updated = 0
        skipped = 0

        for record in records:
            asteroid_id = str(record.get("asteroid_id", "")).strip()
            if asteroid_id in seen_ids:
                skipped += 1
                continue
            seen_ids.add(asteroid_id)
            exists = asteroid_id in asteroid_indexes
            ok, result = validation.validate_asteroid(
                record.get("asteroid_id"), record.get("name"),
                record.get("diameter_m"), record.get("speed_kms"),
                record.get("miss_distance_km"), record.get("approach_date"),
                set(asteroid_indexes), check_duplicate=not exists)
            if not ok:
                skipped += 1
                continue

            asteroid = Asteroid.from_dict(result)
            if exists:
                updated_asteroids[asteroid_indexes[asteroid_id]] = asteroid
                updated += 1
                if asteroid_id in updated_watchlist:
                    updated_watchlist[asteroid_id] = asteroid.name
            else:
                asteroid_indexes[asteroid_id] = len(updated_asteroids)
                updated_asteroids.append(asteroid)
                added += 1

        self.asteroids = updated_asteroids
        self.ids = {asteroid.asteroid_id for asteroid in updated_asteroids}
        self.watchlist = updated_watchlist
        saved, message = self.save_data()
        if not saved:
            self.asteroids = current_asteroids
            self.ids = current_ids
            self.watchlist = current_watchlist
            return False, 0, 0, skipped, message
        return True, added, updated, skipped, message

    def load_data(self):
        self.asteroids = []
        self.ids = set()
        self.watchlist = {}
        messages = []

        try:
            messages.extend(self._initialize_database())
            with closing(sqlite3.connect(self.database_file)) as connection:
                connection.execute("PRAGMA foreign_keys = ON")
                records = connection.execute(
                    "SELECT asteroid_id, name, diameter_m, speed_kms, "
                    "miss_distance_km, approach_date "
                    "FROM asteroids ORDER BY rowid"
                ).fetchall()
                watched_ids = connection.execute(
                    "SELECT asteroid_id FROM watchlist"
                ).fetchall()

            for record in records:
                asteroid = Asteroid(*record)
                self.asteroids.append(asteroid)
                self.ids.add(asteroid.asteroid_id)

            for (asteroid_id,) in watched_ids:
                asteroid = self.find_by_id(asteroid_id)
                if asteroid is not None:
                    self.watchlist[asteroid.asteroid_id] = asteroid.name
        except (OSError, sqlite3.Error) as error:
            self.asteroids = []
            self.ids = set()
            self.watchlist = {}
            return "Database could not be initialized or read: " + str(error)
        return "\n".join(messages)

    def save_data(self):
        try:
            self._initialize_database()
            folder = os.path.dirname(self.database_file)
            if folder != "":
                os.makedirs(folder, exist_ok=True)

            with closing(sqlite3.connect(self.database_file)) as connection:
                connection.execute("PRAGMA foreign_keys = ON")
                with connection:
                    connection.execute("DELETE FROM asteroids")
                    connection.executemany(
                        "INSERT INTO asteroids "
                        "(asteroid_id, name, diameter_m, speed_kms, "
                        "miss_distance_km, approach_date) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        [
                            (asteroid.asteroid_id, asteroid.name,
                             asteroid.diameter_m, asteroid.speed_kms,
                             asteroid.miss_distance_km, asteroid.approach_date)
                            for asteroid in self.asteroids
                        ],
                    )
                    connection.executemany(
                        "INSERT INTO watchlist (asteroid_id) VALUES (?)",
                        [(asteroid_id,) for asteroid_id in self.watchlist],
                    )
        except (OSError, sqlite3.Error) as error:
            return False, "Database error: " + str(error)
        return True, "Data saved to the local database."

    def _initialize_database(self):
        folder = os.path.dirname(self.database_file)
        if folder:
            os.makedirs(folder, exist_ok=True)

        messages = []
        with closing(sqlite3.connect(self.database_file)) as connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute(
                "CREATE TABLE IF NOT EXISTS asteroids ("
                "asteroid_id TEXT PRIMARY KEY, "
                "name TEXT NOT NULL, "
                "diameter_m REAL NOT NULL, "
                "speed_kms REAL NOT NULL, "
                "miss_distance_km REAL NOT NULL, "
                "approach_date TEXT NOT NULL)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS watchlist ("
                "asteroid_id TEXT PRIMARY KEY, "
                "FOREIGN KEY (asteroid_id) REFERENCES asteroids(asteroid_id) "
                "ON DELETE CASCADE)"
            )
            connection.execute(
                "CREATE TABLE IF NOT EXISTS app_metadata ("
                "key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )

            imported = connection.execute(
                "SELECT value FROM app_metadata "
                "WHERE key = 'legacy_json_imported'"
            ).fetchone()
            if imported is None:
                records, watched_ids, import_messages = self._read_legacy_data()
                messages.extend(import_messages)
                with connection:
                    connection.executemany(
                        "INSERT INTO asteroids "
                        "(asteroid_id, name, diameter_m, speed_kms, "
                        "miss_distance_km, approach_date) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        [
                            (record["asteroid_id"], record["name"],
                             record["diameter_m"], record["speed_kms"],
                             record["miss_distance_km"],
                             record["approach_date"])
                            for record in records
                        ],
                    )
                    connection.executemany(
                        "INSERT INTO watchlist (asteroid_id) VALUES (?)",
                        [(asteroid_id,) for asteroid_id in watched_ids],
                    )
                    connection.execute(
                        "INSERT INTO app_metadata (key, value) "
                        "VALUES ('legacy_json_imported', '1')"
                    )
        return messages

    def _read_legacy_data(self):
        messages = []
        loaded_a_list = False
        try:
            with open(self.seed_data_file, "r", encoding="utf-8") as file:
                records = json.load(file)
            if isinstance(records, list):
                loaded_a_list = True
            else:
                messages.append("asteroids.json must contain a list. "
                                "Starting with an empty list.")
                records = []
        except FileNotFoundError:
            messages.append("asteroids.json was not found. "
                            "Starting with an empty list.")
            records = []
        except ValueError:
            messages.append("asteroids.json is empty or broken. "
                            "Starting with an empty list.")
            records = []
        except OSError as error:
            messages.append("asteroids.json could not be read: " + str(error))
            records = []

        imported_records = []
        imported_ids = set()
        skipped = 0
        for record in records:
            if not isinstance(record, dict) or not all(
                    field in record for field in FIELD_NAMES):
                skipped += 1
                continue
            ok, result = validation.validate_asteroid(
                record["asteroid_id"], record["name"], record["diameter_m"],
                record["speed_kms"], record["miss_distance_km"],
                record["approach_date"], imported_ids)
            if not ok:
                skipped += 1
                continue
            imported_records.append(result)
            imported_ids.add(result["asteroid_id"])

        if loaded_a_list and len(records) == 0:
            messages.append("asteroids.json has no records. "
                            "Starting with an empty list.")
        if skipped > 0:
            messages.append(str(skipped) + " bad or duplicate record(s) were skipped.")

        try:
            with open(self.seed_watchlist_file, "r", encoding="utf-8") as file:
                saved_ids = json.load(file)
            if not isinstance(saved_ids, list):
                messages.append("watchlist.json must contain a list. "
                                "Starting with an empty watchlist.")
                saved_ids = []
        except FileNotFoundError:
            saved_ids = []
        except (ValueError, OSError):
            messages.append("watchlist.json is empty or broken. "
                            "Starting with an empty watchlist.")
            saved_ids = []

        valid_ids = set(imported_ids)
        imported_watchlist = []
        missing = 0
        for asteroid_id in saved_ids:
            asteroid_id = str(asteroid_id).strip()
            if asteroid_id not in valid_ids:
                missing += 1
            elif asteroid_id not in imported_watchlist:
                imported_watchlist.append(asteroid_id)
        if missing > 0:
            messages.append(str(missing) + " watchlist ID(s) were not found "
                            "and were ignored.")
        return imported_records, imported_watchlist, messages
