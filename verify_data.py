"""Run the 13 Phase 1 checks against the saved clean dataset and report."""

import argparse
import csv
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow.parquet as pq

from clean_data import (CLEAN_END, CLEAN_PARQUET, DROP_STEPS, FLAGS, PROCESSED, REPORT,
                        SCHEMA, START_DATE, VIOLENT_TYPES, load_boundary, valid_coordinates, week_start)
from fetch_data import CITY_BOUNDARY, FIELDS, RAW_CSV, RAW_END
from splits import assign_split


EXPECTED_SPLITS = {"history": 12, "train": 342, "gap": 2, "val": 52, "test": 52,
                   "unlabeled": 1}
REFERENCE_ROWS = 730_528


def read_counts(report_path):
    counts = {}
    names = {"Raw rows", "Final rows", *DROP_STEPS}
    for line in report_path.read_text(encoding="utf-8").splitlines():
        name, _, value = line.partition(": ")
        if name in names or (len(name) == 4 and name.isdecimal()):
            counts[name] = int(value.replace(",", ""))
    return counts


def audit_raw_download(path):
    start, end = datetime.fromisoformat(START_DATE), datetime.fromisoformat(RAW_END)
    count = previous_id = 0
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        if tuple(next(rows, ())) != FIELDS:
            raise ValueError("Raw CSV header differs from the Socrata download contract.")
        for count, row in enumerate(rows, start=1):
            if len(row) != len(FIELDS):
                raise ValueError(f"Malformed raw CSV record {count:,}.")
            incident_id = int(row[0])
            if incident_id <= previous_id or not start <= datetime.fromisoformat(row[1]) < end:
                raise ValueError(f"Raw CSV record {count:,} has an unordered ID or an out-of-window date.")
            previous_id = incident_id
    return count


def verify(data_dir=PROCESSED, boundary_path=CITY_BOUNDARY, raw_path=None):
    dataset = pq.ParquetFile(data_dir / CLEAN_PARQUET.name)
    if dataset.schema_arrow != SCHEMA:
        print("FAIL 01  Parquet schema matches the Phase 1 contract")
        return False

    frame = dataset.read().to_pandas()
    counts = read_counts(data_dir / REPORT.name)
    dates = frame["date"]
    weeks = pd.DatetimeIndex(frame["week_start"].dropna().unique()).sort_values()
    one_week = pd.Timedelta(7, unit="D")
    expected_weeks = pd.date_range(START_DATE, pd.Timestamp(CLEAN_END) - one_week, freq="W-MON")
    labels = assign_split(pd.Series(expected_weeks, index=expected_weeks))
    final_week = expected_weeks[-1]
    expected_gaps = [pd.Timestamp("2024-10-14"), pd.Timestamp("2025-10-20")]
    years = {str(year): count for year, count in dates.dt.year.value_counts().items()}
    required_counts = {"Raw rows", "Final rows", *DROP_STEPS}
    audited_rows = audit_raw_download(raw_path) if raw_path is not None else None

    checks = [
        ("Parquet schema matches the Phase 1 contract", True),
        ("Nonempty dataset and report totals reconcile",
         required_counts <= counts.keys() and all(value >= 0 for value in counts.values()) and
         (audited_rows is None or counts["Raw rows"] == audited_rows) and
         len(frame) > 0 and counts["Final rows"] == len(frame) ==
         counts["Raw rows"] - sum(counts[step] for step in DROP_STEPS) and
         {name: value for name, value in counts.items() if name.isdecimal()} == years),
        ("Incident IDs are present, positive and unique",
         frame["id"].notna().all() and frame["id"].gt(0).all() and frame["id"].is_unique),
        ("Incident dates are valid and fall in the retained window",
         dates.notna().all() and dates.ge(START_DATE).all() and dates.lt(CLEAN_END).all()),
        ("Coordinates are present and within Chicago's official city limits",
         valid_coordinates(frame, load_boundary(boundary_path)).all()),
        ("Every primary type is in the violent-crime allowlist",
         frame["primary_type"].isin(VIOLENT_TYPES).all()),
        ("Arrest and domestic flags are non-null Booleans",
         all(pd.api.types.is_bool_dtype(frame[column]) and frame[column].notna().all()
             for column in FLAGS)),
        ("Known community areas are in the range 1–77",
         frame["community_area"].dropna().between(1, 77).all()),
        ("Each week starts at midnight on the incident's Monday",
         frame["week_start"].eq(week_start(dates)).all()),
        ("Month, day and hour match the incident date",
         all(frame[column].eq(getattr(dates.dt, column)).all()
             for column in ("month", "day", "hour"))),
        ("All 461 Monday weeks are present", weeks.equals(expected_weeks)),
        ("History, train, validation, test, gap and unlabeled counts match the plan",
         labels.value_counts().to_dict() == EXPECTED_SPLITS),
        ("One-week gaps separate supervised splits and the final week is unlabeled",
         labels.index[labels.eq("gap")].tolist() == expected_gaps and
         labels.index[labels.eq("unlabeled")].tolist() == [final_week] and
         all(labels.loc[gap - one_week] == previous and
             labels.loc[gap + one_week] == following
             for gap, previous, following in zip(expected_gaps, ("train", "val"), ("val", "test")))),
    ]
    passed = sum(bool(ok) for _, ok in checks)
    failed = len(checks) - passed
    lines = [f"{'PASS' if ok else 'FAIL'} {number:02d}  {description}"
             for number, (description, ok) in enumerate(checks, start=1)]
    lines.extend([
        f"{passed} PASS, 0 WARN, {failed} FAIL",
        f"Verified rows: {len(frame):,}",
        f"Documented snapshot: {REFERENCE_ROWS:,} ({len(frame) - REFERENCE_ROWS:+,} rows in this run)",
        "Weeks per split:",
        *(f"  {label}: {count}" for label, count in labels.value_counts().items()),
    ])
    if audited_rows is not None:
        lines.append(f"Raw CSV audited: {audited_rows:,} records with ordered IDs and in-window dates.")
    if not failed:
        lines.append("PHASE 1 PASSED")

    summary = "\n".join(lines)
    with TemporaryDirectory(prefix=".verification-", dir=data_dir) as work_dir:
        pending = Path(work_dir) / "verification_report.txt"
        pending.write_text(summary + "\n", encoding="utf-8")
        pending.replace(data_dir / pending.name)
    print(summary)
    return failed == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROCESSED)
    parser.add_argument("--boundary", type=Path, default=CITY_BOUNDARY)
    parser.add_argument("--audit-raw", type=Path, nargs="?", const=RAW_CSV,
                        help="Also reconcile the report with the original Socrata CSV.")
    args = parser.parse_args()
    raise SystemExit(0 if verify(args.data_dir, args.boundary, args.audit_raw) else 1)
