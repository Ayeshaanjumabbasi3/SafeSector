"""Clean downloaded Chicago crime records in chunks and write a Parquet file."""

import argparse
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import shapely

from fetch_data import BOUNDARY_URL, CITY_BOUNDARY, CLEAN_END, FIELDS, RAW_CSV, RAW_END, ROOT, START_DATE


PROCESSED = ROOT / "data" / "processed"
CLEAN_PARQUET = PROCESSED / "crimes_clean.parquet"
REPORT = PROCESSED / "cleaning_report.txt"
CLEAN_FIELDS = (*FIELDS, "week_start", "month", "day", "hour")
VIOLENT_TYPES = {
    "BATTERY", "ASSAULT", "ROBBERY", "WEAPONS VIOLATION", "CRIMINAL SEXUAL ASSAULT",
    "CRIM SEXUAL ASSAULT", "HOMICIDE",
}
FLAGS = ("arrest", "domestic")
DROP_STEPS = (
    "Unparseable dates",
    "Outside download window",
    "Missing or out-of-range coordinates",
    "Other crime types",
    "Duplicate incident IDs",
    "Final two excluded weeks",
)
SCHEMA = pa.schema([
    ("id", pa.int64()), ("date", pa.timestamp("ns")), ("primary_type", pa.string()),
    ("arrest", pa.bool_()), ("domestic", pa.bool_()), ("community_area", pa.int16()),
    ("latitude", pa.float64()), ("longitude", pa.float64()),
    ("week_start", pa.timestamp("ns")), ("month", pa.int8()), ("day", pa.int8()),
    ("hour", pa.int8()),
])


def load_boundary(path):
    geometry = shapely.from_geojson(path.read_text(encoding="utf-8"))
    boundary = shapely.union_all(shapely.get_parts(geometry))
    if boundary.geom_type not in {"Polygon", "MultiPolygon"} or boundary.is_empty or not boundary.is_valid:
        raise ValueError("Expected a valid, nonempty Chicago city boundary.")
    shapely.prepare(boundary)
    return boundary


def valid_coordinates(frame, boundary):
    coordinates = frame[["longitude", "latitude"]].to_numpy(dtype="float64", na_value=float("nan"))
    return shapely.intersects_xy(boundary, coordinates[:, 0], coordinates[:, 1])


def week_start(dates):
    return dates.dt.normalize() - pd.to_timedelta(dates.dt.dayofweek, unit="D")


def filter_rows(frame, keep, stats, step):
    result = frame.loc[keep].copy()
    stats[step] += len(frame) - len(result)
    return result


def clean_chunk(frame, seen_ids, stats, boundary):
    stats["Raw rows"] += len(frame)
    frame["date"] = pd.to_datetime(frame["date"], format="ISO8601", errors="coerce")
    frame = filter_rows(frame, frame["date"].notna(), stats, DROP_STEPS[0])
    frame = filter_rows(frame, frame["date"].ge(START_DATE) & frame["date"].lt(RAW_END),
                        stats, DROP_STEPS[1])
    for column in ("latitude", "longitude"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("float64")
    frame = filter_rows(frame, valid_coordinates(frame, boundary), stats, DROP_STEPS[2])
    frame["primary_type"] = (frame["primary_type"].str.strip().str.upper()
                             .str.replace(r"\s+", " ", regex=True))
    frame = filter_rows(frame, frame["primary_type"].isin(VIOLENT_TYPES), stats, DROP_STEPS[3])
    if frame["id"].isna().any() or frame["id"].le(0).any():
        raise ValueError("An incident has a missing or invalid ID.")
    unique = ~frame["id"].duplicated() & ~frame["id"].isin(seen_ids)
    frame = filter_rows(frame, unique, stats, DROP_STEPS[4])
    seen_ids.update(frame["id"])
    frame = filter_rows(frame, frame["date"].lt(CLEAN_END), stats, DROP_STEPS[5])
    for column in FLAGS:
        frame[column] = (frame[column].str.strip().str.lower()
                         .map({"true": True, "false": False}).astype("boolean"))
        if frame[column].isna().any():
            raise ValueError(f"Missing or invalid Boolean values in {column}.")
    areas = pd.to_numeric(frame["community_area"], errors="raise")
    # CPD's 0 code and missing codes both mean the community area is unknown.
    frame["community_area"] = areas.mask(areas.eq(0)).astype("Int16")
    frame["week_start"] = week_start(frame["date"])
    frame["month"] = frame["date"].dt.month.astype("int8")
    frame["day"] = frame["date"].dt.day.astype("int8")
    frame["hour"] = frame["date"].dt.hour.astype("int8")
    return frame.loc[:, list(CLEAN_FIELDS)]


def clean(source=RAW_CSV, output_dir=PROCESSED, chunk_size=100_000, boundary_path=CITY_BOUNDARY):
    boundary = load_boundary(boundary_path)
    stats = Counter()
    years = Counter()
    seen_ids = set()
    earliest = pd.Timestamp.max
    latest = pd.Timestamp.min

    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".cleaning-", dir=output_dir) as work_dir:
        staged_data = Path(work_dir) / CLEAN_PARQUET.name
        staged_report = Path(work_dir) / REPORT.name
        raw_types = dict.fromkeys(FIELDS, "string")
        raw_types["id"] = "Int64"
        chunks = pd.read_csv(source, usecols=list(FIELDS), dtype=raw_types, chunksize=chunk_size)
        with chunks, pq.ParquetWriter(staged_data, SCHEMA, compression="zstd") as writer:
            for chunk in chunks:
                frame = clean_chunk(chunk, seen_ids, stats, boundary)
                if frame.empty:
                    continue
                writer.write_table(pa.Table.from_pandas(frame, schema=SCHEMA, preserve_index=False))
                years.update(frame["date"].dt.year.value_counts().to_dict())
                earliest = min(earliest, frame["date"].min())
                latest = max(latest, frame["date"].max())

        kept = sum(years.values())
        if not kept or kept != stats["Raw rows"] - sum(stats[step] for step in DROP_STEPS):
            raise ValueError("The cleaning counts do not reconcile to a nonempty dataset.")

        lines = [
            "CityMind-Risk Phase 1 cleaning report",
            "Source: CPD, Crimes - 2001 to Present (Chicago Data Portal, ijzp-q8t2)",
            f"Raw query dates: {START_DATE} to {RAW_END} (end exclusive, Chicago local time)",
            f"Retained dates: {START_DATE} to {CLEAN_END} (end exclusive)",
            f"Coordinate filter: Chicago's official city polygon, including its boundary ({BOUNDARY_URL})",
            f"Raw rows: {stats['Raw rows']:,}",
            *(f"{step}: {stats[step]:,}" for step in DROP_STEPS),
            f"Final rows: {kept:,}",
            f"First and last records: {earliest} to {latest}",
            "Retained incidents by year:",
            *(f"{year}: {years[year]:,}" for year in sorted(years)),
            "Use these run counts for the report. This run uses the city polygon, "
            "and the live portal may revise historical records.",
        ]
        staged_report.write_text("\n".join(lines) + "\n", encoding="utf-8")
        staged_data.replace(output_dir / CLEAN_PARQUET.name)
        staged_report.replace(output_dir / REPORT.name)
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW_CSV)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED)
    parser.add_argument("--chunk-size", type=int, default=100_000)
    parser.add_argument("--boundary", type=Path, default=CITY_BOUNDARY)
    args = parser.parse_args()
    clean(args.input, args.output_dir, args.chunk_size, args.boundary)
