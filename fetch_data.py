"""Fetch a fixed window of Chicago police incident records from Socrata."""

import argparse
import csv
import io
import json
import time
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
DATASET = "https://data.cityofchicago.org/resource/ijzp-q8t2.csv"
BOUNDARY_URL = "https://data.cityofchicago.org/resource/qqq8-j68g.geojson"
RAW_CSV = ROOT / "data" / "raw" / "crimes_raw.csv"
CITY_BOUNDARY = RAW_CSV.with_name("chicago_city_boundary.geojson")
START_DATE = "2018-01-01"
CLEAN_END = "2026-11-02"
RAW_END = "2026-11-16"
FIELDS = ("id", "date", "primary_type", "arrest", "domestic", "community_area",
          "latitude", "longitude")
DATE_FILTER = f"date >= '{START_DATE}T00:00:00' AND date < '{RAW_END}T00:00:00'"


def read_csv(**query):
    return read_portal(f"{DATASET}?{urlencode(query)}", "text/csv")


def read_portal(url, content_type):
    request = Request(url, headers={"Accept": content_type, "User-Agent": "CityMind-Risk/1.0"})
    for attempt in range(5):
        try:
            with urlopen(request, timeout=60) as response:
                return response.read().decode("utf-8-sig")
        except (OSError, HTTPException) as exc:
            if isinstance(exc, HTTPError) and exc.code < 500 and exc.code not in {408, 429}:
                raise
            if attempt == 4:
                raise
            delay = 2 ** attempt
            if isinstance(exc, HTTPError):
                retry_after = exc.headers.get("Retry-After", "")
                if retry_after.isdigit():
                    delay = int(retry_after)
            print(f"Portal request failed ({exc}). Retrying in {delay}s.", flush=True)
            time.sleep(delay)


def fetch_boundary(output=CITY_BOUNDARY):
    geojson = read_portal(BOUNDARY_URL, "application/geo+json")
    data = json.loads(geojson)
    features = data.get("features", [])
    if data.get("type") != "FeatureCollection" or not features or any(
        (feature.get("geometry") or {}).get("type") not in {"Polygon", "MultiPolygon"}
        for feature in features
    ):
        raise ValueError("The portal did not return the Chicago boundary polygons.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".boundary-", dir=output.parent) as work_dir:
        staged = Path(work_dir) / output.name
        staged.write_text(geojson, encoding="utf-8")
        staged.replace(output)
    print(f"Saved Chicago's city boundary to {output}")


def fetch(output=RAW_CSV, page_size=50_000):
    if not 1 <= page_size <= 50_000:
        raise ValueError("Page size must be between 1 and 50,000.")

    header = read_csv(**{"$select": "count(*) as rows,max(id) as latest_id",
                         "$where": DATE_FILTER})
    snapshot = next(csv.DictReader(io.StringIO(header)))
    expected = int(snapshot["rows"])
    if not expected:
        raise ValueError("The portal returned no rows for the specified dates.")
    latest_id = int(snapshot["latest_id"])
    print(f"Fetching {expected:,} records from {START_DATE} through {RAW_END} (exclusive).",
          flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    last_id = 0
    with TemporaryDirectory(prefix=".download-", dir=output.parent) as work_dir:
        pending = Path(work_dir) / output.name
        with pending.open("w", encoding="utf-8", newline="") as staged:
            writer = csv.writer(staged)
            writer.writerow(FIELDS)
            while written < expected:
                page = read_csv(**{"$select": ",".join(FIELDS),
                                   "$where": f"{DATE_FILTER} AND id > {last_id} AND id <= {latest_id}",
                                   "$order": "id ASC", "$limit": page_size})
                rows = csv.reader(io.StringIO(page, newline=""), strict=True)
                if tuple(next(rows, ())) != FIELDS:
                    raise ValueError("The portal returned an unexpected CSV header.")
                previous_id = last_id
                for row in rows:
                    if len(row) != len(FIELDS):
                        raise ValueError("The portal returned a malformed CSV row.")
                    incident_id = int(row[0])
                    if not last_id < incident_id <= latest_id:
                        raise ValueError("The portal returned a duplicate or unordered incident id.")
                    writer.writerow(row)
                    last_id = incident_id
                    written += 1
                if last_id == previous_id:
                    break
                print(f"Downloaded {written:,} / {expected:,}", flush=True)

        if written != expected or last_id != latest_id:
            raise ValueError(f"Portal count changed during pagination ({written:,} / {expected:,}).")
        pending.replace(output)
    print(f"Saved {written:,} raw records to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RAW_CSV)
    parser.add_argument("--page-size", type=int, default=50_000)
    parser.add_argument("--boundary", type=Path, default=CITY_BOUNDARY)
    parser.add_argument("--boundary-only", action="store_true",
                        help="Download the city boundary for an existing raw incident CSV.")
    args = parser.parse_args()
    fetch_boundary(args.boundary)
    if not args.boundary_only:
        fetch(args.output, args.page_size)
