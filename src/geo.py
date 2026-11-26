"""Shared helpers for the H3 cell geometry and neighborhood."""

import h3
from shapely.geometry import Polygon


def cell_center(cell):
    """Return the center as latitude and longitude."""
    return h3.cell_to_latlng(cell)


def cell_polygon(cell):
    """Return a polygon in longitude/latitude order."""
    return Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(cell)])


def build_adjacency(cells):
    """Return each existing cell's neighbors within the supplied graph."""
    nodes = set(cells)
    return {cell: sorted(nodes.intersection(h3.grid_disk(cell, 1)) - {cell})
            for cell in sorted(nodes)}
