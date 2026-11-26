"""Verify the static feature artifact against its cell and population inputs."""

import argparse
import sys
from collections import deque
from hashlib import file_digest
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import PROC, REPORTS
from src.geo import build_adjacency
from src.osm import PLACE_COLUMNS
from src.static import (AREA_IDS, FEATURE_COLUMNS, OSM_FILE, OUTPUT, assign_areas, community_areas,
                        population_density)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(data_dir=PROC, extract=OSM_FILE):
    cells = pd.read_parquet(data_dir / "cells.parquet").set_index("cell").sort_index()
    static = pd.read_parquet(data_dir / OUTPUT).set_index("cell").sort_index()
    expected_columns = {"lat", "lng", "community_area", *FEATURE_COLUMNS}
    require(set(static.columns) == expected_columns, "Unexpected static feature schema.")
    require(not cells.empty and cells.index.is_unique and static.index.equals(cells.index),
            "Expected one static row for every Phase 2 cell.")
    pd.testing.assert_frame_equal(static[["lat", "lng"]], cells[["lat", "lng"]])
    require(set(static["community_area"]) <= AREA_IDS, "Invalid community-area ID.")
    require(np.isfinite(static[list(FEATURE_COLUMNS)]).to_numpy().all(),
            "Static features must be finite and complete.")
    require(static["pop_density"].gt(0).all() and static["road_km"].ge(0).all(),
            "Population density must be positive and road length must be nonnegative.")
    require(static["road_km"].sum() > 0, "No driving roads were mapped.")
    for column in (*PLACE_COLUMNS, "industrial_hops"):
        require(pd.api.types.is_integer_dtype(static[column]) and static[column].ge(0).all(),
                f"{column} must contain nonnegative integers.")
    require(static[list(PLACE_COLUMNS)].sum().gt(0).all(), "Every OSM place category must be mapped.")
    with extract.open("rb") as source:
        digest = file_digest(source, "sha256").hexdigest()
    report = (data_dir / "static_report.txt").read_text(encoding="utf-8").splitlines()
    require(f"OSM extract SHA-256: {digest}" in report, "The OSM extract differs from the build's source.")

    areas, year = population_density(community_areas())
    expected_area = assign_areas(cells.reset_index(), areas).set_index("cell")["community_area"]
    np.testing.assert_array_equal(static["community_area"], expected_area.reindex(static.index))
    density = areas.set_index("community_area")["pop_density"]
    np.testing.assert_allclose(static["pop_density"], static["community_area"].map(density))

    adjacency = build_adjacency(static.index)
    distances = dict.fromkeys(static.index[static["n_industrial"].gt(0)], 0)
    frontier = deque(distances)
    while frontier:
        cell = frontier.popleft()
        for neighbor in adjacency[cell]:
            if neighbor not in distances:
                distances[neighbor] = distances[cell] + 1
                frontier.append(neighbor)
    unreachable_distance = max(distances.values()) + 1
    expected_hops = [distances.get(cell, unreachable_distance) for cell in static.index]
    np.testing.assert_array_equal(static["industrial_hops"], expected_hops,
                                  err_msg="Industrial hops disagree with the Phase 2 adjacency.")
    lines = [
        f"{len(static):,} static rows match the Phase 2 grid and coordinates.",
        f"Population density matches the {year - 4}–{year} ACS estimates and UTM polygon areas.",
        f"All OSM categories populated | {static['road_km'].sum():,.2f} km of roads in node cells.",
        "The local OpenStreetMap extract matches the recorded source checksum.",
        f"Industrial hops verified for all cells | {len(static) - len(distances)} unreachable.",
        static[list(FEATURE_COLUMNS)].describe().round(2).T.to_string(),
        "PHASE 3 PASSED",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--osm-extract", type=Path, default=OSM_FILE)
    args = parser.parse_args()
    report = check(extract=args.osm_extract)
    (REPORTS / "phase3_gate.txt").write_text(report, encoding="utf-8")
    print(report, end="")
