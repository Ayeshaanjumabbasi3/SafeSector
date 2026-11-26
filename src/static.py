"""Build static features for the Phase 2 cells."""

import argparse
from datetime import date
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import geopandas as gpd
import networkx as nx
import pandas as pd

from clean_data import load_boundary
from fetch_data import CITY_BOUNDARY
from src.config import PROC, RAW, STATIC_FEATURES as FEATURE_COLUMNS
from src.geo import build_adjacency
from src.osm import OSM_URL, PLACE_COLUMNS, UTM, place_counts, road_km


BOUNDARY_FILE = RAW / "community_areas.geojson"
ACS_FILE = RAW / "acs_community_areas.csv"
OSM_FILE = RAW / "chicago.osm.pbf"
AREA_IDS = set(range(1, 78))
OUTPUT = "cell_static.parquet"
BOUNDARY_SOURCE = "https://data.cityofchicago.org/d/igwz-8jzy"
ACS_SOURCE = "https://data.cityofchicago.org/d/t68z-cikk"


def area_names(series):
    return series.str.normalize("NFKC").str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)


def community_areas(path=BOUNDARY_FILE):
    areas = gpd.read_file(path)
    ids = pd.to_numeric(areas["area_numbe"])
    if len(areas) != len(AREA_IDS) or set(ids) != AREA_IDS:
        raise ValueError("Expected one polygon record for each official community area ID (1–77).")
    areas = areas.assign(community_area=ids.astype("int16"), area_key=area_names(areas["community"]))
    areas = areas.to_crs(UTM)
    areas["area_km2"] = areas.geometry.area / 1_000_000
    if (areas["area_key"].isna().any() or not areas["area_key"].is_unique
            or not areas.geometry.is_valid.all() or not areas["area_km2"].gt(0).all()):
        raise ValueError("Expected unique community-area names and valid, positive-area polygons.")
    return areas[["community_area", "area_key", "area_km2", "geometry"]]


def population_density(areas, path=ACS_FILE):
    acs = pd.read_csv(path, usecols=["acs_year", "community_area", "total_population"])
    years = pd.to_numeric(acs["acs_year"], errors="raise")
    latest = years.max()
    acs = acs.loc[years.eq(latest)].copy()
    acs["area_key"] = area_names(acs["community_area"])
    population = pd.to_numeric(acs["total_population"], errors="raise")
    if (not acs["area_key"].is_unique or set(acs["area_key"]) != set(areas["area_key"])
            or not population.gt(0).all() or not population.lt(float("inf")).all()):
        raise ValueError("Expected one positive ACS population estimate for each community area.")
    areas = areas.merge(acs.assign(population=population)[["area_key", "population"]],
                        on="area_key", validate="one_to_one")
    areas["pop_density"] = areas["population"] / areas["area_km2"]
    return areas, int(latest)


def assign_areas(cells, areas):
    centers = gpd.GeoDataFrame(cells[["cell"]], geometry=gpd.points_from_xy(cells.lng, cells.lat),
                               crs=4326).to_crs(UTM)
    lookup = centers.sjoin_nearest(areas[["community_area", "geometry"]], how="left",
                                  distance_col="distance_m")
    # Choose the lowest official area ID when several areas are equally close.
    return (lookup.sort_values(["cell", "distance_m", "community_area"]).drop_duplicates("cell")
            [["cell", "community_area", "distance_m"]])


def industrial_hops(static):
    graph = nx.Graph(build_adjacency(static["cell"]))
    sources = static.loc[static["n_industrial"].gt(0), "cell"].to_list()
    if not sources:
        raise ValueError("No node contains industrial land in the OSM extract.")
    distances = nx.multi_source_dijkstra_path_length(graph, sources)
    hops = static["cell"].map(distances)
    return hops.fillna(max(distances.values()) + 1).astype("int32"), int(hops.isna().sum())


def build(extract=OSM_FILE, data_dir=PROC):
    if not extract.is_file():
        raise FileNotFoundError(f"Missing OSM extract: {extract}. Download it from {OSM_URL}")
    cells = pd.read_parquet(data_dir / "cells.parquet")
    areas, year = population_density(community_areas())
    assignment = assign_areas(cells, areas)
    static = cells.merge(assignment[["cell", "community_area"]], on="cell", validate="one_to_one")
    static = static.merge(areas[["community_area", "pop_density"]], on="community_area",
                          validate="many_to_one")
    boundary = load_boundary(CITY_BOUNDARY)
    places = place_counts(extract, boundary)
    roads = road_km(extract, boundary)
    static = static.join(places, on="cell", validate="one_to_one").join(roads, on="cell",
                                                                     validate="one_to_one")
    static[list(PLACE_COLUMNS)] = static[list(PLACE_COLUMNS)].fillna(0).astype("int32")
    static["road_km"] = static["road_km"].fillna(0)
    static["industrial_hops"], unreachable = industrial_hops(static)
    totals = static[list(PLACE_COLUMNS)].sum()
    if len(static) != len(cells) or not totals.gt(0).all() or not static["road_km"].sum() > 0:
        raise ValueError("The static table lost cells or an OSM feature category is empty.")

    with extract.open("rb") as source:
        checksum = file_digest(source, "sha256").hexdigest()
    lines = [
        "CityMind-Risk Phase 3 static feature report",
        f"Report generated {date.today().isoformat()}",
        f"Community areas: {BOUNDARY_SOURCE}",
        f"ACS community area population estimates ({year - 4}–{year}): {ACS_SOURCE}",
        f"OpenStreetMap places and industrial land use: © OpenStreetMap contributors, {OSM_URL}",
        f"OpenStreetMap driving-road network (OSMnx drive preset): © OpenStreetMap contributors, {OSM_URL}",
        "OSM attribution: https://www.openstreetmap.org/copyright",
        f"OSM extract SHA-256: {checksum}",
        f"Grid cells: {len(static):,} | Community areas represented: {static['community_area'].nunique()}",
        f"Centers assigned to the nearest polygon from outside its footprint: {assignment['distance_m'].gt(1e-6).sum()}",
        f"Cells without a graph path to industrial land: {unreachable} "
        "(one hop beyond the maximum reachable distance)",
        "Density uses total ACS population divided by UTM polygon area in square kilometers. "
        "The ACS estimates allocate census geography to community areas. Other demographic fields are excluded.",
        "Each qualifying OSM object is counted at its representative point. "
        "Physical driving edges are counted once and clipped at the city boundary before midpoint assignment.",
        "The static source snapshots are reused for all modeled weeks, including historic weeks.",
        "Mapped object totals in node cells: " + ", ".join(f"{name} {total:,}" for name, total in totals.items()),
        f"Mapped physical road length in node cells: {static['road_km'].sum():,.2f} km",
        static[list(FEATURE_COLUMNS)].describe().round(2).T.to_string(),
    ]
    report = "\n".join(lines) + "\n"
    with TemporaryDirectory(prefix=".static-", dir=data_dir) as staged:
        stage = Path(staged)
        static.to_parquet(stage / OUTPUT, index=False)
        (stage / "static_report.txt").write_text(report, encoding="utf-8")
        (stage / OUTPUT).replace(data_dir / OUTPUT)
        (stage / "static_report.txt").replace(data_dir / "static_report.txt")
    print(report, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--osm-extract", type=Path, default=OSM_FILE)
    args = parser.parse_args()
    build(args.osm_extract)
