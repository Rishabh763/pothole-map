import networkx as nx
import pytest
from pothole.geo.enu import offset_latlon
from pothole.geo.snap import RoadSnapper

LAT0, LON0 = 19.125, 72.91


def graph():
    """A north-south two-way road and a parallel one-way service road 12 m east (southbound)."""
    G = nx.MultiDiGraph(crs="epsg:4326")
    a = (LAT0, LON0)
    b = offset_latlon(*a, 0, 200)
    c = offset_latlon(*a, 12, 0)
    d = offset_latlon(*a, 12, 200)
    for n, (lat, lon) in {1: a, 2: b, 3: c, 4: d}.items():
        G.add_node(n, x=lon, y=lat)
    G.add_edge(1, 2, 0, name="Adi Shankaracharya Marg", oneway=False, highway="primary")
    G.add_edge(2, 1, 0, name="Adi Shankaracharya Marg", oneway=False, highway="primary")
    G.add_edge(4, 3, 0, name="Service Road", oneway=True, highway="service")
    return G


def test_heading_aware_snapping():
    s = RoadSnapper(graph(), max_distance_m=25, max_bearing_diff_deg=45)
    p = offset_latlon(LAT0, LON0, 7, 100)         # closer to the service road (5 m) than main road (7 m)
    north = s.snap(*p, heading_deg=0)
    assert north.road_name == "Adi Shankaracharya Marg" and north.edge_id == "1-2-0"
    south = s.snap(*p, heading_deg=180)
    assert south.road_name == "Service Road" and south.distance_m == pytest.approx(5, abs=0.2)
    assert s.snap(*p, heading_deg=90) is None      # crossing traffic matches nothing


def test_two_way_either_direction_flag():
    G = graph()
    G.remove_edge(2, 1, 0)                        # only one directed edge left for the two-way road
    p = offset_latlon(LAT0, LON0, 1, 50)
    assert RoadSnapper(G, two_way_either_direction=True).snap(*p, heading_deg=180).edge_id == "1-2-0"
    # without either-direction matching, the only southbound edge (the service road) wins
    assert RoadSnapper(G, two_way_either_direction=False).snap(*p, heading_deg=180).edge_id == "4-3-0"


def test_out_of_range():
    p = offset_latlon(LAT0, LON0, 100, 100)
    assert RoadSnapper(graph()).snap(*p, heading_deg=0) is None
