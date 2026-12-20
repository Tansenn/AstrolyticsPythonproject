import argparse
import csv
import json
import math
import os
import sqlite3
import time
from contextlib import closing
from datetime import date, datetime
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.nasa_api import NasaApiError, read_api_key  # noqa: E402


BASE_FOLDER = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
DATABASE_FILE = os.path.join(BASE_FOLDER, "data", "astrolytics.db")
JPL_CAD_URL = "https://ssd-api.jpl.nasa.gov/cad.api"
NASA_BROWSE_URL = "https://api.nasa.gov/neo/rest/v1/neo/browse"
JPL_PAGE_SIZE = 1000
NASA_PAGE_INTERVAL_SECONDS = 4.1
AU_KM = 149597870.7
START_DATE = "1900-01-01"


class DatasetImportError(Exception):
    pass


def normalize_designation(value):
    return " ".join(str(value or "").strip().upper().split())


def _number(value):
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _create_tables(connection):
    connection.executescript(
        "CREATE TABLE IF NOT EXISTS ml_close_approaches ("
        "designation_key TEXT NOT NULL, "
        "designation TEXT NOT NULL, "
        "orbit_id TEXT NOT NULL, "
        "julian_date REAL, "
        "approach_datetime TEXT NOT NULL, "
        "miss_distance_au REAL, "
        "miss_distance_km REAL, "
        "distance_min_au REAL, "
        "distance_max_au REAL, "
        "relative_velocity_km_s REAL, "
        "velocity_infinity_km_s REAL, "
        "time_uncertainty TEXT, "
        "absolute_magnitude REAL, "
        "diameter_km REAL, "
        "diameter_sigma_km REAL, "
        "full_name TEXT, "
        "PRIMARY KEY (designation_key, orbit_id, approach_datetime));"
        "CREATE INDEX IF NOT EXISTS idx_ml_approach_date "
        "ON ml_close_approaches(approach_datetime);"
        "CREATE TABLE IF NOT EXISTS ml_asteroid_catalog ("
        "designation_key TEXT PRIMARY KEY, "
        "neo_reference_id TEXT NOT NULL UNIQUE, "
        "designation TEXT NOT NULL, "
        "name TEXT NOT NULL, "
        "name_limited TEXT, "
        "absolute_magnitude_h REAL, "
        "diameter_min_km REAL, "
        "diameter_max_km REAL, "
        "is_potentially_hazardous INTEGER, "
        "is_sentry_object INTEGER, "
        "eccentricity REAL, "
        "semi_major_axis_au REAL, "
        "inclination_deg REAL, "
        "orbital_period_days REAL, "
        "data_arc_days INTEGER);"
        "CREATE TABLE IF NOT EXISTS ml_import_state ("
        "source TEXT PRIMARY KEY, "
        "date_min TEXT NOT NULL, "
        "date_max TEXT NOT NULL, "
        "next_cursor INTEGER NOT NULL, "
        "total_records INTEGER, "
        "complete INTEGER NOT NULL DEFAULT 0);"
    )


def _import_end_date(connection):
    row = connection.execute(
        "SELECT date_max FROM ml_import_state ORDER BY source LIMIT 1"
    ).fetchone()
    return row[0] if row else date.today().isoformat()


def _get_state(connection, source, end_date, initial_cursor):
    row = connection.execute(
        "SELECT date_min, date_max, next_cursor, total_records, complete "
        "FROM ml_import_state WHERE source = ?",
        (source,),
    ).fetchone()
    if row is None:
        with connection:
            connection.execute(
                "INSERT INTO ml_import_state "
                "(source, date_min, date_max, next_cursor) VALUES (?, ?, ?, ?)",
                (source, START_DATE, end_date, initial_cursor),
            )
        return initial_cursor, None, False

    date_min, saved_end_date, cursor, total, complete = row
    if date_min != START_DATE or saved_end_date != end_date:
        raise DatasetImportError(
            "Saved import range does not match. Use --refresh to start a new import.")
    return cursor, total, bool(complete)


def _save_state(connection, source, end_date, cursor, total, complete):
    with connection:
        connection.execute(
            "UPDATE ml_import_state SET date_min = ?, date_max = ?, "
            "next_cursor = ?, total_records = ?, complete = ? WHERE source = ?",
            (START_DATE, end_date, cursor, total, int(complete), source),
        )


def _request_json(url, service, timeout=30, retries=0):
    request = Request(url, headers={"Accept": "application/json"})
    for attempt in range(retries + 1):
        try:
            with urlopen(request, timeout=timeout) as response:
                return json.load(response), response.headers
        except HTTPError as error:
            if error.code in (500, 502, 503, 504) and attempt < retries:
                delay = min(5 * (2 ** attempt), 30)
                print(
                    service + " temporarily returned HTTP "
                    + str(error.code) + "; retrying in " + str(delay)
                    + " seconds.",
                    flush=True,
                )
                time.sleep(delay)
                continue
            message = service + " returned HTTP " + str(error.code) + "."
            if error.code == 429:
                message += " The request limit may have been reached; wait before resuming."
            raise DatasetImportError(message) from None
        except (URLError, TimeoutError, OSError) as error:
            if attempt < retries:
                delay = min(5 * (2 ** attempt), 30)
                print(
                    service + " connection timed out or failed; retrying in "
                    + str(delay) + " seconds.",
                    flush=True,
                )
                time.sleep(delay)
                continue
            reason = getattr(error, "reason", error)
            raise DatasetImportError(
                service + " request failed: " + str(reason)) from None
        except (UnicodeDecodeError, ValueError) as error:
            raise DatasetImportError(
                service + " returned invalid JSON: " + str(error)) from None
    raise DatasetImportError(service + " request failed after retries.")


def _cad_record(row, fields):
    item = dict(zip(fields, row))
    designation = str(item.get("des") or "").strip()
    designation_key = normalize_designation(designation)
    approach_datetime = datetime.strptime(
        item["cd"], "%Y-%b-%d %H:%M").strftime("%Y-%m-%d %H:%M:%S")
    distance = _number(item.get("dist"))
    return (
        designation_key,
        designation,
        str(item.get("orbit_id") or ""),
        _number(item.get("jd")),
        approach_datetime,
        distance,
        distance * AU_KM if distance is not None else None,
        _number(item.get("dist_min")),
        _number(item.get("dist_max")),
        _number(item.get("v_rel")),
        _number(item.get("v_inf")),
        item.get("t_sigma_f"),
        _number(item.get("h")),
        _number(item.get("diameter")),
        _number(item.get("diameter_sigma")),
        str(item.get("fullname") or "").strip(),
    )


def import_jpl_close_approaches(connection, end_date):
    cursor, total, complete = _get_state(connection, "jpl_cad", end_date, 0)
    if complete:
        print("JPL CAD import already complete.")
        return

    while True:
        params = urlencode({
            "date-min": START_DATE,
            "date-max": end_date,
            "neo": "true",
            "body": "Earth",
            "dist-max": "0.05",
            "diameter": "true",
            "fullname": "true",
            "limit": JPL_PAGE_SIZE,
            "limit-from": cursor,
        })
        payload, _ = _request_json(
            JPL_CAD_URL + "?" + params, "JPL CAD")
        if not isinstance(payload, dict):
            raise DatasetImportError("JPL CAD returned an unexpected response.")
        signature = payload.get("signature", {})
        if not isinstance(signature, dict) or signature.get("version") != "1.5":
            raise DatasetImportError(
                "Unexpected JPL CAD API version; expected 1.5.")
        fields = payload.get("fields")
        rows = payload.get("data", [])
        if not isinstance(fields, list) or not isinstance(rows, list):
            raise DatasetImportError("JPL CAD returned an unexpected data format.")
        total = payload.get("total", total)
        if not rows:
            if total == 0:
                complete = True
                _save_state(connection, "jpl_cad", end_date, cursor, total, complete)
                break
            raise DatasetImportError(
                "JPL CAD returned an empty page before all records were imported.")

        parsed_rows = []
        skipped = 0
        for row in rows:
            try:
                parsed = _cad_record(row, fields)
                if not parsed[0]:
                    skipped += 1
                else:
                    parsed_rows.append(parsed)
            except (KeyError, TypeError, ValueError):
                skipped += 1

        next_cursor = cursor + len(rows)
        complete = next_cursor >= total
        with connection:
            connection.executemany(
                "INSERT OR REPLACE INTO ml_close_approaches VALUES "
                "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                parsed_rows,
            )
            connection.execute(
                "UPDATE ml_import_state SET next_cursor = ?, total_records = ?, "
                "complete = ? WHERE source = ?",
                (next_cursor, total, int(complete), "jpl_cad"),
            )
        cursor = next_cursor
        print(
            "JPL CAD: " + str(min(cursor, total)) + "/"
            + str(total) + " encounters imported"
            + (", " + str(skipped) + " invalid rows skipped" if skipped else ""),
            flush=True,
        )
        if complete:
            break


def _catalog_record(item):
    designation = str(item.get("designation") or "").strip()
    designation_key = normalize_designation(designation)
    neo_id = str(item.get("neo_reference_id") or "").strip()
    if not designation_key or not neo_id:
        return None

    estimated = item.get("estimated_diameter", {})
    if not isinstance(estimated, dict):
        estimated = {}
    kilometers = estimated.get("kilometers", {})
    if not isinstance(kilometers, dict):
        kilometers = {}
    orbit = item.get("orbital_data", {})
    if not isinstance(orbit, dict):
        orbit = {}
    hazardous = item.get("is_potentially_hazardous_asteroid")
    sentry = item.get("is_sentry_object")
    return (
        designation_key,
        neo_id,
        designation,
        str(item.get("name") or ""),
        item.get("name_limited"),
        _number(item.get("absolute_magnitude_h")),
        _number(kilometers.get("estimated_diameter_min")),
        _number(kilometers.get("estimated_diameter_max")),
        int(hazardous) if isinstance(hazardous, bool) else None,
        int(sentry) if isinstance(sentry, bool) else None,
        _number(orbit.get("eccentricity")),
        _number(orbit.get("semi_major_axis")),
        _number(orbit.get("inclination")),
        _number(orbit.get("orbital_period")),
        int(orbit["data_arc_in_days"])
        if isinstance(orbit.get("data_arc_in_days"), int) else None,
    )


def import_nasa_catalog(connection, end_date, api_key):
    cursor, total_pages, complete = _get_state(
        connection, "nasa_catalog", end_date, 0)
    if complete:
        print("NASA catalog import already complete.")
        return

    last_request_at = None
    while True:
        if last_request_at is not None:
            wait = NASA_PAGE_INTERVAL_SECONDS - (time.monotonic() - last_request_at)
            if wait > 0:
                time.sleep(wait)

        params = urlencode({"page": cursor, "api_key": api_key})
        last_request_at = time.monotonic()
        payload, _ = _request_json(
            NASA_BROWSE_URL + "?" + params, "NASA NeoWs catalog",
            timeout=60, retries=3)
        if not isinstance(payload, dict):
            raise DatasetImportError(
                "NASA NeoWs returned an unexpected catalog response.")
        page_info = payload.get("page", {})
        objects = payload.get("near_earth_objects")
        if not isinstance(page_info, dict) or not isinstance(objects, list):
            raise DatasetImportError(
                "NASA NeoWs returned an unexpected catalog format.")

        total_pages = page_info.get("total_pages", total_pages)
        total_records = page_info.get("total_elements")
        if not isinstance(total_pages, int) or not isinstance(total_records, int):
            raise DatasetImportError(
                "NASA NeoWs omitted catalog pagination information.")
        if not objects and cursor < total_pages:
            raise DatasetImportError(
                "NASA NeoWs returned an empty page before the catalog ended.")

        parsed_rows = []
        skipped = 0
        for item in objects:
            if not isinstance(item, dict):
                skipped += 1
                continue
            record = _catalog_record(item)
            if record is None:
                skipped += 1
                continue
            parsed_rows.append(record)

        next_cursor = cursor + 1
        complete = next_cursor >= total_pages
        with connection:
            connection.executemany(
                "INSERT OR REPLACE INTO ml_asteroid_catalog VALUES "
                "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                parsed_rows,
            )
            connection.execute(
                "UPDATE ml_import_state SET next_cursor = ?, total_records = ?, "
                "complete = ? WHERE source = ?",
                (next_cursor, total_pages, int(complete), "nasa_catalog"),
            )
        cursor = next_cursor
        page_size = page_info.get("size")
        if not isinstance(page_size, int) or page_size <= 0:
            page_size = len(objects)
        imported = min(cursor * page_size, total_records)
        print(
            "NASA catalog: " + str(imported) + "/" + str(total_records)
            + " asteroids imported (page " + str(cursor) + "/"
            + str(total_pages) + ")"
            + (", " + str(skipped) + " invalid rows skipped" if skipped else ""),
            flush=True,
        )
        if complete:
            break


def _write_csv(connection, query, output_path):
    temp_path = output_path + ".tmp"
    try:
        with closing(connection.execute(query)) as rows:
            with open(temp_path, "w", newline="", encoding="utf-8-sig") as file:
                writer = csv.writer(file)
                writer.writerow([column[0] for column in rows.description])
                writer.writerows(rows)
        os.replace(temp_path, output_path)
    except OSError:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise


def export_jpl_dataset(connection):
    data_folder = os.path.dirname(DATABASE_FILE)
    os.makedirs(data_folder, exist_ok=True)
    _write_csv(
        connection,
        "SELECT designation, orbit_id, julian_date, approach_datetime, "
        "miss_distance_au, miss_distance_km, distance_min_au, distance_max_au, "
        "relative_velocity_km_s, velocity_infinity_km_s, time_uncertainty, "
        "absolute_magnitude, diameter_km, diameter_sigma_km, full_name "
        "FROM ml_close_approaches ORDER BY approach_datetime, designation",
        os.path.join(data_folder, "ml_jpl_close_approaches.csv"),
    )


def export_catalog_dataset(connection):
    data_folder = os.path.dirname(DATABASE_FILE)
    os.makedirs(data_folder, exist_ok=True)
    _write_csv(
        connection,
        "SELECT neo_reference_id, designation, name, name_limited, "
        "absolute_magnitude_h, diameter_min_km, diameter_max_km, "
        "is_potentially_hazardous, is_sentry_object, eccentricity, "
        "semi_major_axis_au, inclination_deg, orbital_period_days, data_arc_days "
        "FROM ml_asteroid_catalog ORDER BY designation",
        os.path.join(data_folder, "ml_asteroid_catalog.csv"),
    )


def export_training_dataset(connection):
    data_folder = os.path.dirname(DATABASE_FILE)
    os.makedirs(data_folder, exist_ok=True)
    _write_csv(
        connection,
        "SELECT c.designation, c.full_name, c.orbit_id, c.julian_date, "
        "c.approach_datetime, c.miss_distance_au, c.miss_distance_km, "
        "c.distance_min_au, c.distance_max_au, c.relative_velocity_km_s, "
        "c.velocity_infinity_km_s, c.time_uncertainty, "
        "COALESCE(c.absolute_magnitude, a.absolute_magnitude_h) "
        "AS absolute_magnitude_h, c.diameter_km, c.diameter_sigma_km, "
        "a.neo_reference_id, a.name AS nasa_name, a.diameter_min_km, "
        "a.diameter_max_km, a.is_potentially_hazardous, a.is_sentry_object, "
        "a.eccentricity, a.semi_major_axis_au, a.inclination_deg, "
        "a.orbital_period_days, a.data_arc_days "
        "FROM ml_close_approaches c LEFT JOIN ml_asteroid_catalog a "
        "ON c.designation_key = a.designation_key "
        "ORDER BY c.approach_datetime, c.designation",
        os.path.join(data_folder, "ml_training_dataset.csv"),
    )


def run_import(jpl_only=False, refresh=False, yes=False):
    os.makedirs(os.path.dirname(DATABASE_FILE), exist_ok=True)
    with closing(sqlite3.connect(DATABASE_FILE)) as connection:
        _create_tables(connection)
        if refresh:
            if not yes and input(
                    "This clears only the ML import tables and checkpoints. "
                    "Continue? [y/N] ").strip().lower() != "y":
                print("Refresh cancelled.")
                return
            with connection:
                connection.execute("DELETE FROM ml_close_approaches")
                connection.execute("DELETE FROM ml_asteroid_catalog")
                connection.execute("DELETE FROM ml_import_state")
            for filename in (
                    "ml_jpl_close_approaches.csv",
                    "ml_asteroid_catalog.csv",
                    "ml_training_dataset.csv"):
                path = os.path.join(os.path.dirname(DATABASE_FILE), filename)
                if os.path.exists(path):
                    os.remove(path)

        end_date = _import_end_date(connection)
        api_key = ""
        if not jpl_only:
            api_key = read_api_key()
            _, _, catalog_complete = _get_state(
                connection, "nasa_catalog", end_date, 0)
            if not catalog_complete and (
                    not api_key or api_key == "DEMO_KEY"):
                raise DatasetImportError(
                    "A personal NASA API key is required for the full catalog. "
                    "Set NASA_API_KEY in the project .env file.")

        _get_state(connection, "jpl_cad", end_date, 0)
        print("Importing JPL Earth close approaches from "
              + START_DATE + " through " + end_date + ".")
        import_jpl_close_approaches(connection, end_date)
        export_jpl_dataset(connection)

        if jpl_only:
            print("JPL CSV exported to data\\ml_jpl_close_approaches.csv")
            return

        cursor, total_pages, complete = _get_state(
            connection, "nasa_catalog", end_date, 0)
        if not complete and not yes:
            pages_left = max(0, total_pages - cursor) if total_pages else 3167
            estimate_minutes = int(
                pages_left * NASA_PAGE_INTERVAL_SECONDS / 60)
            print(
                "NASA catalog requests left: about " + str(pages_left)
                + " pages. At the safe request pace this may take about "
                + str(estimate_minutes // 60) + "h "
                + str(estimate_minutes % 60) + "m. Progress is saved after "
                "every page, so the import can be resumed later.")
            if input("Continue with the NASA catalog import? [y/N] "
                     ).strip().lower() != "y":
                print("NASA catalog import cancelled; JPL data is saved.")
                return

        import_nasa_catalog(connection, end_date, api_key)
        export_catalog_dataset(connection)
        export_training_dataset(connection)
        close_approach_count = connection.execute(
            "SELECT COUNT(*) FROM ml_close_approaches").fetchone()[0]
        matched_count = connection.execute(
            "SELECT COUNT(*) FROM ml_close_approaches c "
            "JOIN ml_asteroid_catalog a "
            "ON c.designation_key = a.designation_key"
        ).fetchone()[0]
        catalog_count = connection.execute(
            "SELECT COUNT(*) FROM ml_asteroid_catalog").fetchone()[0]
        print("ML dataset ready: " + str(close_approach_count)
              + " close approaches, " + str(catalog_count)
              + " catalog objects; " + str(matched_count)
              + " close approaches matched to NASA classification.")
        print("CSV files: data\\ml_training_dataset.csv and "
              "data\\ml_asteroid_catalog.csv")


def main():
    parser = argparse.ArgumentParser(
        description="Import historical NASA/JPL data for ML exploration.")
    parser.add_argument(
        "--jpl-only", action="store_true",
        help="download JPL close approaches without crawling the NASA catalog")
    parser.add_argument(
        "--refresh", action="store_true",
        help="clear only ML import data and start a fresh import")
    parser.add_argument(
        "--yes", action="store_true",
        help="skip confirmation prompts")
    arguments = parser.parse_args()
    try:
        run_import(
            jpl_only=arguments.jpl_only,
            refresh=arguments.refresh,
            yes=arguments.yes,
        )
    except (DatasetImportError, NasaApiError, OSError, sqlite3.Error) as error:
        print("ML dataset import failed: " + str(error))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
