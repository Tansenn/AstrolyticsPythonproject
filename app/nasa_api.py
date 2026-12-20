import json
import os
from datetime import date, timedelta
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from . import validation


NASA_FEED_URL = "https://api.nasa.gov/neo/rest/v1/feed"
REQUEST_TIMEOUT_SECONDS = 20


class NasaApiError(Exception):
    pass


def read_api_key():
    api_key = os.environ.get("NASA_API_KEY", "").strip()
    if api_key:
        return api_key

    env_file = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")  # project root
    try:
        with open(env_file, "r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                name, separator, value = line.partition("=")
                if separator and name.strip() == "NASA_API_KEY":
                    return value.strip().strip("\"'")
    except FileNotFoundError:
        return ""
    except OSError as error:
        raise NasaApiError("Could not read the .env file: " + str(error)) from error
    return ""


def fetch_upcoming_asteroids(start_date=None):
    if start_date is None:
        start_date = date.today()
    end_date = start_date + timedelta(days=6)
    api_key = read_api_key() or "DEMO_KEY"
    query = urlencode({
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "api_key": api_key,
    })
    request = Request(
        NASA_FEED_URL + "?" + query,
        headers={"Accept": "application/json"},
    )

    try:
        with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            payload = json.load(response)
    except HTTPError as error:
        detail = ""
        try:
            body = json.loads(error.read().decode("utf-8"))
            detail = body.get("error", {}).get("message", "")
        except (OSError, UnicodeDecodeError, ValueError, AttributeError):
            pass
        message = "NASA NeoWs returned HTTP " + str(error.code) + "."
        if detail:
            message += " " + detail
        elif error.code == 429:
            message += " The request limit may have been reached; set NASA_API_KEY to a personal API key."
        raise NasaApiError(message) from error
    except (URLError, TimeoutError) as error:
        raise NasaApiError(
            "Could not connect to NASA NeoWs: " + str(error)) from error
    except OSError as error:
        raise NasaApiError(
            "Could not read the NASA NeoWs response: " + str(error)) from error
    except (UnicodeDecodeError, ValueError) as error:
        raise NasaApiError(
            "NASA NeoWs returned a response that was not valid JSON.") from error

    if not isinstance(payload, dict) or not isinstance(
            payload.get("near_earth_objects"), dict):
        raise NasaApiError("NASA NeoWs returned an unexpected response format.")

    records_by_id = {}
    skipped = 0
    for daily_records in payload["near_earth_objects"].values():
        if not isinstance(daily_records, list):
            continue
        for item in daily_records:
            try:
                asteroid_id = str(item["neo_reference_id"])
                estimated_diameter = item["estimated_diameter"]["meters"]
                diameter = (
                    float(estimated_diameter["estimated_diameter_min"])
                    + float(estimated_diameter["estimated_diameter_max"])
                ) / 2
                approaches = item["close_approach_data"]
                approach = min(
                    (entry for entry in approaches
                     if start_date <= date.fromisoformat(
                         entry["close_approach_date"]) <= end_date),
                    key=lambda entry: entry["close_approach_date"],
                )
                record = {
                    "asteroid_id": asteroid_id,
                    "name": item["name"],
                    "diameter_m": diameter,
                    "speed_kms": approach["relative_velocity"][
                        "kilometers_per_second"],
                    "miss_distance_km": approach["miss_distance"]["kilometers"],
                    "approach_date": approach["close_approach_date"],
                }
                ok, validated = validation.validate_asteroid(
                    record["asteroid_id"], record["name"],
                    record["diameter_m"], record["speed_kms"],
                    record["miss_distance_km"], record["approach_date"], set())
                if not ok:
                    skipped += 1
                    continue
                current = records_by_id.get(asteroid_id)
                if current is None or validated["approach_date"] < current[
                        "approach_date"]:
                    records_by_id[asteroid_id] = validated
            except (KeyError, TypeError, ValueError, StopIteration):
                skipped += 1

    if not records_by_id:
        raise NasaApiError(
            "NASA NeoWs returned no valid asteroid records for "
            + start_date.isoformat() + " through " + end_date.isoformat()
            + ". Skipped " + str(skipped) + " invalid record(s).")

    records = sorted(
        records_by_id.values(),
        key=lambda record: (record["approach_date"], record["asteroid_id"]),
    )
    return records, start_date, end_date, skipped
