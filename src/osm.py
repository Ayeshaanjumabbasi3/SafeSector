"""Derive place counts and physical road length from a local OpenStreetMap extract."""

from pathlib import Path
from tempfile import TemporaryDirectory

import geopandas as gpd
import h3
import osmium
import osmnx as ox
import pandas as pd
import shapely

from src.config import H3_RES, OSM_PLACE_FEATURES as PLACE_COLUMNS


UTM = 26916
OSM_URL = "https://download.bbbike.org/osm/bbbike/Chicago/Chicago.osm.pbf"
BAR_AMENITIES = {"bar", "pub", "nightclub"}


def h3_cells(points):
    return [h3.latlng_to_cell(lat, lng, H3_RES) for lat, lng in zip(points.y, points.x)]


def place_counts(extract, boundary):
    """Count each tagged OSM object once using a representative point."""
    print("Reading school, hospital, nightlife and industrial tags from the OSM extract.", flush=True)
    processor = (osmium.FileProcessor(extract).with_locations().with_areas()
                 .with_filter(osmium.filter.KeyFilter("amenity", "landuse")))
    factory = osmium.geom.WKBFactory()
    places = {}
    for item in processor:
        amenity = item.tags.get("amenity")
        industrial = item.tags.get("landuse") == "industrial"
        counts = (amenity == "school", amenity == "hospital", amenity in BAR_AMENITIES, industrial)
        if not any(counts):
            continue

        if item.is_node() and item.location.valid():
            key = ("n", item.id)
            point = shapely.Point(item.location.lon, item.location.lat)
        elif item.is_area():
            key = ("w" if item.from_way() else "r", item.orig_id())
            point = shapely.from_wkb(factory.create_multipolygon(item)).representative_point()
        elif item.is_way() and not item.is_closed() and not industrial:
            key = ("w", item.id)
            if sum(node.location.valid() for node in item.nodes) < 2:
                continue
            point = shapely.from_wkb(factory.create_linestring(item)).representative_point()
        else:
            continue
        if boundary.covers(point):
            places[key] = (h3.latlng_to_cell(point.y, point.x, H3_RES), *counts)

    if not places:
        raise ValueError("No tagged places inside Chicago were found in the OSM extract.")
    return pd.DataFrame(places.values(), columns=("cell", *PLACE_COLUMNS)).groupby("cell").sum()


def local_road_extract(source, destination, bounds):
    """Keep full highway ways near Chicago with the nodes OSMnx needs."""
    west, south, east, north = bounds
    processor = (osmium.FileProcessor(source).with_locations()
                 .with_filter(osmium.filter.EntityFilter(osmium.osm.WAY))
                 .with_filter(osmium.filter.KeyFilter("highway")))
    with osmium.BackReferenceWriter(destination, ref_src=source) as writer:
        for way in processor:
            coords = [(node.lon, node.lat) for node in way.nodes if node.location.valid()]
            if not coords:
                continue
            lng, lat = zip(*coords)
            if min(lng) <= east and max(lng) >= west and min(lat) <= north and max(lat) >= south:
                writer.add_way(way)


def road_km(extract, boundary):
    """Measure physical drivable edges, after clipping to the city, by their midpoints."""
    print("Building OSMnx's driving network from the OSM extract.", flush=True)
    with TemporaryDirectory(prefix="safe-sector-roads-") as work_dir:
        local = Path(work_dir) / "city-highways.osm.pbf"
        local_road_extract(extract, local, boundary.bounds)
        graph = ox.graph.graph_from_pbf(local, network_type="drive", retain_all=True)
    edges = ox.convert.graph_to_gdfs(ox.convert.to_undirected(graph), nodes=False)
    clipped = gpd.clip(edges[["geometry"]], boundary, keep_geom_type=True).explode(index_parts=True)
    lines = clipped.loc[clipped.geom_type.eq("LineString")].to_crs(UTM)
    if lines.empty:
        raise ValueError("No drivable road segments inside Chicago were found in the OSM extract.")
    midpoints = lines.geometry.interpolate(0.5, normalized=True).to_crs(4326)
    return (pd.Series(lines.length.to_numpy() / 1_000, index=h3_cells(midpoints), name="road_km")
            .groupby(level=0).sum().rename_axis("cell"))
