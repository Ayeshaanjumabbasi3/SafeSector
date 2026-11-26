"""Assign calendar-based splits to Monday week starts."""

import pandas as pd

from fetch_data import CLEAN_END, START_DATE


SPLIT_STARTS = (
    (START_DATE, "history"),
    ("2018-03-26", "train"),
    ("2024-10-14", "gap"),
    ("2024-10-21", "val"),
    ("2025-10-20", "gap"),
    ("2025-10-27", "test"),
    ("2026-10-26", "unlabeled"),
)


def assign_split(week_start):
    """Return one split name per week, preserving the index for Series inputs."""
    scalar = pd.api.types.is_scalar(week_start)
    dates = pd.to_datetime(pd.Series(week_start), errors="coerce")
    valid = (dates.dt.dayofweek.eq(0) & dates.eq(dates.dt.normalize()) &
             dates.ge(START_DATE) & dates.lt(CLEAN_END))
    if not valid.all():
        raise ValueError("Week starts must be Mondays at midnight from 2018-01-01 to 2026-10-26.")
    labels = pd.Series(index=dates.index, dtype="string", name="split")
    ends = [start for start, _ in SPLIT_STARTS[1:]] + [CLEAN_END]
    for (start, label), end in zip(SPLIT_STARTS, ends):
        labels.loc[dates.ge(start) & dates.lt(end)] = label
    return labels.iloc[0] if scalar else labels
