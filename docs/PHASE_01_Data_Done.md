# Phase 1: Data Engineering (DONE, 25 Nov)

**Depends on:** nothing. **Feeds:** Phase 2.

## Rebuild from an empty workspace

From the project root, use Python 3.12 to create a virtual environment and run the stages in order.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python fetch_data.py
python clean_data.py
python verify_data.py --audit-raw
```

On Windows, use `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` in PowerShell for the first two lines.

The paginated download uses the live Chicago Data Portal, filters incident dates from 1 January 2018 through 15 November 2026 inclusive, and saves the raw CSV only after the downloaded count matches the portal query. Cleaning excludes the two weeks starting 2 and 9 November, retaining incidents through 1 November 2026. The cleaner tests reported coordinates against Chicago’s official municipal polygon and accepts points on its boundary. Phase 3 uses community-area polygons to assign cells to areas. [Chicago municipal boundary](https://data.cityofchicago.org/d/qqq8-j68g)

If you already have the raw CSV and only need its boundary file, run `python fetch_data.py --boundary-only`.

## Files

| File | What it is |
|---|---|
| `fetch_data.py` | Downloads the Phase 1 date window via the Socrata API |
| `data/raw/crimes_raw.csv` | Raw incident records for the selected fields and dates |
| `data/raw/chicago_city_boundary.geojson` | Official polygon used to screen incident coordinates |
| `clean_data.py` | Chunked cleaning, violent types only |
| `verify_data.py` | 13 automatic checks |
| `splits.py` | `assign_split(week_start)` returns the split name of each week |
| `data/processed/crimes_clean.parquet` | Cleaned violent incidents for 2018-01-01 to 2026-11-01 |
| `data/processed/cleaning_report.txt` | Row counts for every cleaning step (paste into the report) |
| `data/processed/verification_report.txt` | Results from the 13 checks and the time-split counts |

## Reference snapshot

Use the counts in the generated cleaning report when describing a fresh download. The current audited run retained **728,577** records after the municipal polygon filter. The original snapshot figures below remain for reference.

- Raw rows: 2,161,394. Coordinates dropped: 34,466. Other crime types dropped: 1,393,787. Incomplete last weeks dropped: 2,613.
- Final: 730,528 rows, `13 PASS, 0 WARN, 0 FAIL`.
- Per year: 2018 87,345 | 2019 86,495 | 2020 77,679 | 2021 79,623 | 2022 81,434 | 2023 88,509 | 2024 88,411 | 2025 76,962 | 2026 64,070 (to 1 Nov).
- Violent types kept: BATTERY, ASSAULT, ROBBERY, WEAPONS VIOLATION, CRIMINAL SEXUAL ASSAULT, CRIM SEXUAL ASSAULT (older spelling), HOMICIDE.

## Time split (from `verify_data.py`)

| Split | Weeks | Week starting |
|---|---|---|
| history | 12 | 2018-01-01 to 2018-03-19 |
| train | 342 | 2018-03-26 to 2024-10-07 |
| gap | 2 | 2024-10-14 and 2025-10-20 |
| val | 52 | 2024-10-21 to 2025-10-13 |
| test | 52 | 2025-10-27 to 2026-10-19 |
| unlabeled | 1 | 2026-10-26 (the following week is outside the retained window) |

## Setup checks before Phase 2

The Phase 1 workspace includes `src/__init__.py` and the `checks`, `tests`, `reports`, and `models` directories. The `.gitignore` excludes the virtual environment, raw downloads, the incident-level Parquet file, and Python bytecode.

1. Check the H3 version 4 API that Phase 2 uses.

```powershell
python -c "import h3; print(h3.__version__); print(h3.latlng_to_cell(41.88, -87.63, 8))"
```

It should print a version starting with `4` and a cell ID such as `882664c...`.

2. Confirm the split labels and counts that Phase 2 expects.

```powershell
python -c "import pandas as pd; from splits import assign_split; w=pd.date_range('2018-01-01','2026-10-26',freq='7D'); s=assign_split(pd.Series(w)); print(type(s)); print(pd.Series(list(s)).value_counts())"
```

The expected counts are `train 342`, `val 52`, `test 52`, `history 12`, `gap 2`, and `unlabeled 1`.

## Gate to enter Phase 2
- `data/processed/crimes_clean.parquet` exists and `python verify_data.py` prints `PHASE 1 PASSED`.
- The `h3` and `assign_split` checks above work.
