# SPDX-License-Identifier: Apache-2.0
"""Tests of the refinement regions of variable-resolution global meshes.

The distances are checked against brute force on many boundary points, the
sizes against the fork's rule, and the icosahedral points against the
subdivision's own properties.
"""

import ast
import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from chiltepin.agents.mpas import _global_mesh
from chiltepin.agents.mpas import _refinement as refinement_module

R = refinement_module
EARTH = R.EARTH_RADIUS_KM
CIRCLE = {"center_lat": 40.0, "center_lon": -100.0, "radius_km": 1600.0}
ELLIPSE = {
    "center_lat": 50.0,
    "center_lon": 170.0,
    "semi_major_axis_km": 2500.0,
    "semi_minor_axis_km": 900.0,
    "orientation_degrees": 30.0,
}
POLYGON = {
    "vertices": [[36, -10], [44, -12], [58, -6], [62, 10], [56, 28], [42, 30], [35, 15]]
}


def refined(*regions, background=120.0, profile="linear", scale=1.0):
    return R.refinement_of(background, list(regions), profile, scale)


def region(shape, block, resolution=30.0):
    return {"resolution_km": resolution, shape: dict(block)}


def random_points(count, seed=0):
    random = np.random.default_rng(seed)
    points = random.normal(size=(count, 3))
    return points / np.linalg.norm(points, axis=1, keepdims=True)


def near(shape, block, count, extra_km=3000.0, seed=0):
    middle = np.array(R.center(shape, block))
    reach = (R.reach_km(shape, block) + extra_km) / EARTH
    return R._points_in_cap(np.random.default_rng(seed), middle, reach, count)


def dense_boundary(shape, block, spacing_km):
    """Return boundary points about ``spacing_km`` apart, made with numpy."""
    if shape != "ellipse":
        return np.array(R.boundary_points(shape, block, spacing_km))
    middle = np.array(R.center(shape, block))
    north, east = R._frame(middle)
    a, b = block["semi_major_axis_km"], block["semi_minor_axis_km"]
    turn = math.radians(block.get("orientation_degrees", 0.0))
    azimuth = np.linspace(0, 2 * np.pi, int(2 * np.pi * a / spacing_km) * 8)
    u = azimuth - turn
    angle = a * b / np.sqrt((b * np.cos(u)) ** 2 + (a * np.sin(u)) ** 2) / EARTH
    direction = np.cos(azimuth)[:, None] * north + np.sin(azimuth)[:, None] * east
    return np.cos(angle)[:, None] * middle + np.sin(angle)[:, None] * direction


def brute_distance(shape, block, points, spacing_km=0.2):
    """Return the unsigned distance from points to many boundary points."""
    edge = dense_boundary(shape, block, spacing_km)
    out = []
    for start in range(0, len(points), 20):
        cosines = np.clip(points[start : start + 20] @ edge.T, -1, 1)
        out.append(np.arccos(cosines.max(axis=1)))
    return EARTH * np.concatenate(out)


def test_module_imports_only_the_standard_library_at_the_top():
    source = Path(R.__file__).read_text()
    imported = set()
    for node in ast.parse(source).body:
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module.split(".")[0])
    assert imported <= {"collections", "math", "pathlib", "typing", "chiltepin"}


# Vectors


def test_destination_and_azimuth_agree():
    for lat, lon in ((10.0, 20.0), (-60.0, 170.0), (89.9, 0.0)):
        middle = R.unit(lat, lon)
        for azimuth in (0.0, 0.5, 2.0, -2.5):
            point = R._destination(middle, azimuth, 0.3)
            assert R._angle(middle, point) == pytest.approx(0.3)
            assert R._azimuth(middle, point) == pytest.approx(azimuth)
    # North from a point is toward the north pole
    north = R._destination(R.unit(0.0, 0.0), 0.0, 0.1)
    assert north[2] > 0 and north[1] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("lat", [90.0, -90.0])
def test_at_a_pole_north_is_toward_longitude_180(lat):
    pole = (0.0, 0.0, 1.0 if lat > 0 else -1.0)
    point = R._destination(pole, 0.0, 0.1)
    if lat > 0:
        assert point[0] < 0
    else:
        assert point[0] > 0
    assert R._azimuth(pole, point) == pytest.approx(0.0)
    north, east = R._frame(np.array(pole))
    assert np.allclose(north, [-1.0 if lat > 0 else 1.0, 0.0, 0.0])
    assert np.allclose(np.cross(north, pole), east)


def test_arc_distance_of_a_point_and_of_an_arc_of_no_length():
    a, b = R.unit(0, 0), R.unit(0, 10)
    # Beside the arc, beyond its end, and at the pole of its great circle
    assert R._arc_distance(R.unit(5, 5), a, b) == pytest.approx(math.radians(5))
    assert R._arc_distance(R.unit(0, 20), a, b) == pytest.approx(math.radians(10))
    assert R._arc_distance((0.0, 0.0, 1.0), a, b) == pytest.approx(math.pi / 2)
    assert R._arc_distance(R.unit(0, 3), a, a) == pytest.approx(math.radians(3))


# Shapes


@pytest.mark.parametrize(
    ("vertices", "convex"),
    [
        (POLYGON["vertices"], True),
        (POLYGON["vertices"][::-1], True),
        ([[0, 0], [0, 10], [10, 5]], True),
        ([[0, 0], [10, 5]], False),
        # A turn the other way
        ([[0, 0], [0, 10], [3, 5], [10, 10], [10, 0]], False),
        # A star turns the same way at every vertex, and edges that cross
        ([[0, 0], [9.5, 6.9], [-3.6, 11.2], [-3.6, -11.2], [9.5, -6.9]], False),
        ([[0, 0], [10, 10], [10, 0], [0, 10]], False),
        # A repeated vertex, and three in a line
        ([[0, 0], [0, 0], [10, 5]], False),
        ([[0, 0], [0, 5], [0, 10], [10, 5]], False),
        # Opposite vertices, and a polygon too large for a hemisphere
        ([[0, 0], [0, 180], [10, 90]], False),
        ([[0, 0], [0, 120], [0, -120]], False),
        ([[0, 0], [0, 0], [0, 0]], False),
    ],
)
def test_polygon_convex(vertices, convex):
    assert R.polygon_convex(vertices) is convex


def test_reach_and_width_of_each_shape():
    assert R.reach_km("circle", CIRCLE) == 1600.0
    assert R.minimum_width_km("circle", CIRCLE) == 3200.0
    assert R.reach_km("ellipse", ELLIPSE) == 2500.0
    assert R.minimum_width_km("ellipse", ELLIPSE) == 1800.0
    square = {"vertices": [[-5, -5], [-5, 5], [5, 5], [5, -5]]}
    side = EARTH * math.radians(10)
    assert R.minimum_width_km("polygon", square) == pytest.approx(side, rel=0.01)
    corner = EARTH * R._angle(R.unit(0, 0), R.unit(5, 5))
    assert R.reach_km("polygon", square) == pytest.approx(corner)


@pytest.mark.parametrize(
    ("shape", "block"),
    [
        ("circle", CIRCLE),
        ("ellipse", ELLIPSE),
        ("polygon", POLYGON),
        # Across the antimeridian, and around a pole
        ("circle", {"center_lat": 0.0, "center_lon": 179.0, "radius_km": 800.0}),
        (
            "ellipse",
            {
                "center_lat": 89.0,
                "center_lon": 0.0,
                "semi_major_axis_km": 6000.0,
                "semi_minor_axis_km": 300.0,
                "orientation_degrees": 95.0,
            },
        ),
        (
            "ellipse",
            {
                "center_lat": -10.0,
                "center_lon": -179.0,
                "semi_major_axis_km": 1200.0,
                "semi_minor_axis_km": 1100.0,
            },
        ),
        ("polygon", {"vertices": [[80, 0], [80, 120], [80, -120]]}),
        ("polygon", {"vertices": [[-5, 175], [-5, -175], [5, -175], [5, 175]]}),
    ],
)
def test_signed_distances_against_brute_force(shape, block):
    points = near(shape, block, 400)
    brute = brute_distance(shape, block, points)
    vector = R._signed_distances({"shape": shape, "block": block}, points)
    scalar = np.array([R.signed_distance(shape, block, p) for p in points[:60]])
    # Within the reference's own spacing
    assert np.abs(np.abs(vector) - brute).max() < 0.1
    assert np.abs(np.abs(scalar) - brute[:60]).max() < 0.1
    assert np.array_equal(np.sign(vector[:60]), np.sign(scalar))
    # Inside is negative: the center of each of these is inside
    assert R.signed_distance(shape, block, R.center(shape, block)) < 0


def test_the_major_axis_points_at_the_orientation_as_create_region_s():
    """create_region turns an ellipse's major axis clockwise from north."""
    middle = R.unit(ELLIPSE["center_lat"], ELLIPSE["center_lon"])
    major = R._destination(middle, math.radians(30), 2500 / EARTH)
    minor = R._destination(middle, math.radians(120), 900 / EARTH)
    for point in (major, minor):
        assert R.signed_distance("ellipse", ELLIPSE, point) == pytest.approx(
            0.0, abs=0.01
        )
    # Due north is inside the major axis's reach, but past the boundary there
    north = R._destination(middle, 0.0, 2000 / EARTH)
    assert R.signed_distance("ellipse", ELLIPSE, north) > 0


def test_distances_inside_an_ellipse_need_not_be_exact():
    block = {"shape": "ellipse", "block": ELLIPSE}
    # Within the semi-minor axis of the center, all inside
    inside = near("ellipse", ELLIPSE, 200, extra_km=-1700.0)
    assert (R._signed_distances(block, inside, exact=False) == -1.0).all()
    points = near("ellipse", ELLIPSE, 300)
    exact = R._signed_distances(block, points)
    rough = R._signed_distances(block, points, exact=False)
    assert np.allclose(rough[exact > 0], exact[exact > 0])
    assert (rough[exact <= 0] < 0).all()


def test_boundary_points_are_no_farther_apart_than_asked():
    for shape, block in (
        ("circle", CIRCLE),
        ("ellipse", ELLIPSE),
        ("polygon", POLYGON),
    ):
        points = R.boundary_points(shape, block, 25.0)
        gaps = [
            EARTH * R._angle(points[k], points[(k + 1) % len(points)])
            for k in range(len(points))
        ]
        assert max(gaps) <= 25.0 * 1.001
        assert all(abs(R.signed_distance(shape, block, p)) < 0.05 for p in points[::50])
    # A polygon with a repeated vertex has that vertex once for its empty edge
    repeated = {"vertices": [[0, 0], [0, 0], [0, 10], [10, 5]]}
    assert len(R.boundary_points("polygon", repeated, 5000.0)) == 4


def test_the_ellipse_sweep_is_made_once():
    R._AZIMUTH_CACHE.clear()
    R.signed_distance("ellipse", ELLIPSE, R.unit(0, 0))
    R.signed_distance("ellipse", ELLIPSE, R.unit(10, 0))
    assert len(R._AZIMUTH_CACHE) == 1


# Refinements


def test_resolutions_snap_to_their_divisions():
    assert R.snapped_km(30.0) == (30.0, 256)
    assert R.snapped_km(13.0) == (7680 / 591, 591)
    result = refined(region("circle", CIRCLE, 13.0), background=100.0)
    assert result["background_km"] == 7680 / 77
    assert result["background_division"] == 77
    (only,) = result["regions"]
    assert only["resolution_km"] == 7680 / 591 and only["division"] == 591
    assert only["shape"] == "circle" and only["block"] == CIRCLE


def test_transition_widths_follow_the_fork():
    # The README's 12 to 60 km gives 1600 km
    assert R.transition_width_km(12, 60, 1.0, "linear") == pytest.approx(1600)
    assert R.transition_width_km(12, 60, 1.0, "smoothstep") == pytest.approx(3000)
    assert R.transition_width_km(12, 60, 2.0, "linear") == pytest.approx(3200)


FAR_CIRCLE = {"center_lat": -30.0, "center_lon": 140.0, "radius_km": 1600.0}


def test_regions_that_can_be_made_pass():
    both = refined(region("circle", FAR_CIRCLE), region("polygon", POLYGON, 15.0))
    R.check_regions(both)
    R.check_overlaps(both)


@pytest.mark.parametrize(
    ("regions", "message"),
    [
        ([region("circle", CIRCLE, 120.0)], "not finer than the background"),
        ([region("circle", CIRCLE, 240.0)], "not finer than the background"),
        (
            [region("circle", {**CIRCLE, "radius_km": 1000.0})],
            r"2000 km across at its narrowest, 67 cells of 30 km, and a region needs "
            "at least 100 cells, 3000 km",
        ),
        (
            [
                region("circle", CIRCLE),
                region("circle", {**CIRCLE, "center_lon": -60.0}),
            ],
            r"transitions of refinements\[0\] and refinements\[1\] overlap",
        ),
        (
            [region("circle", CIRCLE), region("circle", CIRCLE)],
            r"their shapes are 0 km apart",
        ),
    ],
)
def test_regions_that_cannot_be_made(regions, message):
    """Each region on its own is checked first, then the overlaps."""
    result = refined(*regions)
    with pytest.raises(ValueError, match=message):
        R.check_regions(result)
        R.check_overlaps(result)


def test_the_overlap_is_sampled_at_least_a_kilometer_apart(monkeypatch):
    spacings = []
    original = R.boundary_points

    def recorded(shape, block, spacing_km):
        spacings.append(spacing_km)
        return original(shape, block, spacing_km)

    monkeypatch.setattr(R, "boundary_points", recorded)
    # Transitions a third of a kilometer wide, near enough to be measured
    first, second = refined(
        region("circle", CIRCLE),
        region("circle", {**CIRCLE, "center_lon": -60.0}),
        scale=1e-4,
    )["regions"]
    assert first["transition_km"] < 1.0
    R.separation_km(first, second, 1e9)
    assert set(spacings) == {R.OVERLAP_MIN_SPACING_KM}


def test_overlaps_are_not_checked_with_each_region():
    """They are costly, so the agent leaves them to a task."""
    R.check_regions(refined(region("circle", CIRCLE), region("circle", CIRCLE)))


def test_ellipse_samples_are_the_boundary_points_made_with_numpy():
    for spacing in (5.0, 50.0):
        made = R._ellipse_samples(ELLIPSE, spacing)
        assert np.allclose(made, R.boundary_points("ellipse", ELLIPSE, spacing))
    # They are measured against the other shape like any boundary points
    first = refined(region("ellipse", ELLIPSE))["regions"][0]
    other = {**ELLIPSE, "center_lon": -150.0}
    second = refined(region("ellipse", other))["regions"][0]
    apart = R.separation_km(first, second, 1e9)
    scalar = min(
        R.signed_distance("ellipse", other, point)
        for point in R.boundary_points("ellipse", ELLIPSE, 10.0)
    )
    assert apart == pytest.approx(scalar, abs=10.0)


def test_separation_is_measured_only_near():
    first = refined(region("circle", CIRCLE))["regions"][0]
    far = refined(region("circle", {**CIRCLE, "center_lon": 80.0}))["regions"][0]
    # Far apart, by their centers and reaches alone
    gap = R.separation_km(first, far, 6000.0)
    assert gap > 6000.0
    # Near: the gap between two circles is exact to the sampling
    second = refined(region("circle", {**CIRCLE, "center_lon": -40.0}))["regions"][0]
    apart = EARTH * R._angle(R.unit(40, -100), R.unit(40, -40)) - 3200
    assert R.separation_km(first, second, 1e9) == pytest.approx(apart, abs=10.0)
    # One inside the other
    inner = refined(region("circle", {**CIRCLE, "radius_km": 1700.0}))["regions"][0]
    assert R.separation_km(first, inner, 6000.0) == 0.0


def test_the_size_grid_spacing():
    # Wide transitions: 0.1 degree, unless the finest cells are coarser
    wide = refined(region("circle", {**CIRCLE, "radius_km": 1000.0}, 3.0))
    assert R.hfun_spacing_deg(wide) == pytest.approx(0.1)
    coarse = refined(region("circle", CIRCLE, 30.0))
    assert R.hfun_spacing_deg(coarse) == pytest.approx(
        180 / math.ceil(180 / (15 / 111.19492664455873))
    )
    # A narrow transition: 50 grid points across it, 100 / 50 = 2 km
    narrow = refined(region("circle", CIRCLE, 2.0), background=5.0)
    assert narrow["regions"][0]["transition_km"] == pytest.approx(100.0)
    degree = EARTH * math.pi / 180
    assert R.hfun_spacing_deg(narrow) == pytest.approx(
        180 / math.ceil(180 * degree / 2)
    )
    # Never more points than the cap: half of 1 km cells would be 3.2 billion
    tiny = refined(region("circle", CIRCLE, 1.0), background=1.5)
    spacing = R.hfun_spacing_deg(tiny)
    assert R.hfun_points(spacing) <= R.HFUN_MAX_POINTS
    assert R.hfun_points(spacing) > 0.99 * R.HFUN_MAX_POINTS
    assert 180.0 / spacing == pytest.approx(round(180.0 / spacing))


def test_the_size_follows_the_fork_s_rule():
    blocks = (region("circle", CIRCLE),)
    for profile in ("linear", "smoothstep"):
        result = refined(*blocks, profile=profile)
        width = result["regions"][0]["transition_km"]
        middle = R.unit(40, -100)
        distances = np.array([-500.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5]) * np.array(
            [1, 1, width, width, width, width, width]
        )
        points = np.array(
            [R._destination(middle, 1.0, (1600 + d) / EARTH) for d in distances]
        )
        t = np.clip(distances / width, 0, 1)
        shape = t if profile == "linear" else 6 * t**5 - 15 * t**4 + 10 * t**3
        assert np.allclose(R.size_km(result, points), 30 + 90 * shape)
    # Far from every region, the background
    assert R.size_km(refined(*blocks), [R.unit(-40, 80)])[0] == 120.0


def test_the_size_of_two_regions_is_the_smaller():
    result = refined(region("circle", CIRCLE), region("polygon", POLYGON, 15.0))
    points = random_points(20000)
    alone = [
        refined(region("circle", CIRCLE)),
        refined(region("polygon", POLYGON, 15.0)),
    ]
    expected = np.minimum(R.size_km(alone[0], points), R.size_km(alone[1], points))
    assert np.allclose(R.size_km(result, points), expected)


def test_the_size_changes_no_faster_than_the_gradient():
    for profile in ("linear", "smoothstep"):
        for scale in (1.0, 2.0):
            result = refined(region("ellipse", ELLIPSE), profile=profile, scale=scale)
            middle = R.unit(50, 170)
            for azimuth in (0.0, 1.0, 2.0):
                distance = np.linspace(0, 6000, 6001) / EARTH
                points = np.array(
                    [R._destination(middle, azimuth, d) for d in distance]
                )
                size = R.size_km(result, points)
                steps = np.abs(np.diff(size)) / (EARTH * np.diff(distance))
                assert steps.max() <= R.MAX_GRADIENT / scale * 1.01


# The size grid


def test_the_size_grid_file(tmp_path):
    result = refined(region("circle", CIRCLE))
    spacing = 6.0
    count = R.write_hfun(tmp_path / "HFUN.msh", result, spacing)
    lines = (tmp_path / "HFUN.msh").read_text().splitlines()
    assert lines[:3] == ["MSHID=3;ellipsoid-grid", "NDIMS=2", "COORD=1;61"]
    longitudes, latitudes = R.grid_axes(spacing)
    assert count == 61 * 31 == R.hfun_points(spacing)
    assert lines[3 + 61] == "COORD=2;31"
    assert lines[3 + 61 + 1 + 31] == f"VALUE={count}; 1"
    values = np.array([float(v) for v in lines[3 + 61 + 1 + 31 + 1 :]])
    # Each longitude's latitudes in turn, as create_hfun.py writes them
    expected = R.size_km(result, R._grid_vectors(longitudes, latitudes))
    assert values.size == count and np.allclose(values, expected)
    assert np.isclose(float(lines[3]), -math.pi) and np.isclose(
        float(lines[3 + 60]), math.pi
    )


def test_the_size_grid_error_falls_as_the_grid_gets_finer():
    result = refined(region("polygon", POLYGON, 15.0))
    errors = [R.hfun_error(result, spacing) for spacing in (2.0, 0.5, 0.1)]
    assert errors[0] > errors[1] > errors[2] > 0
    assert errors[2] < R.HFUN_ERROR_WARN


def test_points_in_a_cap_are_within_it():
    middle = np.array(R.unit(80, 30))
    points = R._points_in_cap(np.random.default_rng(1), middle, 0.2, 1000)
    angles = np.arccos(np.clip(points @ middle, -1, 1))
    assert angles.max() <= 0.2 + 1e-12 and np.allclose(
        np.linalg.norm(points, axis=1), 1
    )


# The points a mesh starts from


def icosahedron_file(path):
    """Write an icosahedron of the Earth's radius, as ICOS.msh is written."""
    phi = (1 + 5**0.5) / 2
    vertices = np.array(
        [
            [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
            [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
            [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
        ],
        dtype=float,
    )  # fmt: skip
    vertices *= EARTH / np.linalg.norm(vertices, axis=1, keepdims=True)
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]  # fmt: skip
    lines = ["MSHID=3;EUCLIDEAN-MESH", "NDIMS=3", "POINT=12"]
    lines += [";".join(f"{c:.17g}" for c in v) + ";0" for v in vertices]
    lines += ["TRIA3=20"] + [f"{a};{b};{c};0" for a, b, c in faces]
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def icosahedron(tmp_path):
    return icosahedron_file(tmp_path / "ICOS.msh")


def all_points(faces, parts):
    return R.division_points(faces, parts)


def test_the_divided_icosahedron_has_its_count_of_points(icosahedron):
    faces = R.icosahedron_faces(icosahedron)
    assert faces.shape == (20, 3, 3)
    for parts in (1, 2, 5, 16):
        points = all_points(faces, parts)
        # Each once: faces share edges and corners, which one face makes
        assert len(points) == _global_mesh.cell_count(parts)
        assert len(np.unique(np.round(points, 9), axis=0)) == len(points)
        assert np.allclose(np.linalg.norm(points, axis=1), 1.0)
    # Halving an edge gives the middle of its great circle
    face = faces[0]
    halves = R.face_points(face, 2, [1])
    middle = (face[1] + face[2]) / np.linalg.norm(face[1] + face[2])
    assert any(
        np.allclose(p, (face[0] + face[1]) / np.linalg.norm(face[0] + face[1]))
        for p in halves
    )
    assert any(
        np.allclose(p, (face[0] + face[2]) / np.linalg.norm(face[0] + face[2]))
        for p in halves
    )
    assert not any(np.allclose(p, middle) for p in halves)
    # Points are as evenly spaced as sphtri_subdiv's: neighbors within 15%
    points = all_points(faces, 16)
    cosines = points @ points.T
    np.fill_diagonal(cosines, -1)
    nearest = np.arccos(np.clip(cosines.max(axis=1), -1, 1))
    assert nearest.max() / nearest.min() < 1.25


@pytest.mark.parametrize("block", [64, 7])
def test_core_points_are_the_divided_icosahedron_s_in_the_core(
    icosahedron, monkeypatch, block
):
    # Small tiles have seams across the core, which crosses faces' edges
    monkeypatch.setattr(R, "SUBDIVISION_BLOCK", block)
    faces = R.icosahedron_faces(icosahedron)
    result = refined(region("circle", CIRCLE, 120.0), background=480.0)
    core = R.core_points(faces, 64, result, 120.0)
    # Those of the whole division that are in the circle
    every = all_points(faces, 64)
    inside = every[R._signed_distances(result["regions"][0], every) <= 0]
    assert len(core) == len(inside)
    assert np.allclose(np.sort(core, axis=0), np.sort(inside, axis=0))
    # A resolution of no region has no points
    assert R.core_points(faces, 64, result, 30.0).shape == (0, 3)


def test_tiles_far_from_a_core_are_not_made(icosahedron, monkeypatch):
    faces = R.icosahedron_faces(icosahedron)
    small = {**CIRCLE, "radius_km": 500.0}
    result = refined(region("circle", small, 7.5), background=60.0)
    monkeypatch.setattr(R, "SUBDIVISION_BLOCK", 16)
    made = []
    original = R._mapped

    def counted(face, parts, layer, column):
        made.append(layer.size)
        return original(face, parts, layer, column)

    monkeypatch.setattr(R, "_mapped", counted)
    core = R.core_points(faces, 1024, result, 7.5)
    # About the circle's area over a cell's; icosahedral cells vary by about 15%
    cells = math.pi * 500**2 / (math.sqrt(3) / 2 * 7.5**2)
    assert len(core) == pytest.approx(cells, rel=0.15)
    assert np.allclose(R.size_km(result, core), 7680 / 1024)
    # Points are made only in tiles near the core, of the division's 10.5 M
    assert sum(made) < 0.01 * _global_mesh.cell_count(1024)


def test_start_points_have_none_in_transitions(tmp_path, icosahedron):
    faces = R.icosahedron_faces(icosahedron)
    background = all_points(faces, 16) * EARTH
    R.write_points(tmp_path / "INIT.msh", background)
    result = refined(region("circle", CIRCLE, 120.0), background=480.0)
    start = R.start_points(tmp_path / "INIT.msh", icosahedron, result)
    size = R.size_km(result, start / np.linalg.norm(start, axis=1, keepdims=True))
    assert set(np.round(size, 6)) == {120.0, 480.0}
    assert np.allclose(np.linalg.norm(start, axis=1), EARTH)
    assert (size == 120.0).sum() == len(R.core_points(faces, 64, result, 120.0))
    kept = R.size_km(result, background / EARTH) == 480.0
    assert (size == 480.0).sum() == kept.sum() < len(background)


def test_points_files(tmp_path):
    points = np.array([[1.5, 0.25, -3.0], [2.0, 1.0, 0.5]])
    R.write_points(tmp_path / "P.msh", points)
    assert (tmp_path / "P.msh").read_text().splitlines() == [
        "MSHID=3;EUCLIDEAN-MESH",
        "NDIMS=3",
        "POINT=2",
        "1.5;0.25;-3;0",
        "2;1;0.5;0",
    ]
    read, triangles = R.read_points(tmp_path / "P.msh")
    assert np.array_equal(read, points) and triangles is None


def test_great_circle_steps_of_no_length():
    a = np.array([[0.0, 0.0, 1.0]])
    out = R._slerp(a, a, np.array([0.5]))
    assert np.allclose(out, a)


# Zones and the files mkgrid reads


def test_zones_divide_the_points():
    # Regions that can be made together, whose transitions do not meet
    result = refined(region("circle", FAR_CIRCLE), region("polygon", POLYGON, 15.0))
    points = random_points(50000)
    zones = dict(R.zones(result, points))
    assert list(zones) == [
        "core 0",
        "transition 0",
        "core 1",
        "transition 1",
        "background",
    ]
    total = sum(zones.values())
    assert (total == 1).all()
    size = R.size_km(result, points)
    assert np.allclose(size[zones["core 0"]], 30.0)
    assert np.allclose(size[zones["core 1"]], 7680 / 512)
    assert np.allclose(size[zones["background"]], 120.0)
    for name, fine in (("transition 0", 30), ("transition 1", 15)):
        assert ((size[zones[name]] >= fine) & (size[zones[name]] <= 120)).all()


def test_the_configuration_grid_nc_records():
    result = refined(region("ellipse", ELLIPSE), region("polygon", POLYGON, 15.0))
    text = R.config_text(
        result, {"jigsaw": "1" * 40, "mkgrid": "0123"}, {"spacing_deg": 0.1}
    )
    config = yaml.safe_load(text)
    assert config["mesh"] == {
        "resolution": 120.0,
        "transition_profile": "linear",
        "transition_scale": 1.0,
        "refinements": [
            {
                "resolution": 30.0,
                "shape": "ellipse",
                "center_latitude": 50.0,
                "center_longitude": 170.0,
                "semi_major": 2500.0,
                "semi_minor": 900.0,
                "orientation": 30.0,
            },
            {"resolution": 15.0, "shape": "polygon", "vertices": POLYGON["vertices"]},
        ],
    }
    assert config["chiltepin"]["refinement"] == json.loads(json.dumps(result))
    assert config["chiltepin"]["hfun"] == {"spacing_deg": 0.1}
    # A commit of digits stays a string
    assert config["chiltepin"]["mkgrid"] == "0123"
    code = R.density_code(result)
    assert json.loads(code.split("refinement = ", 1)[1]) == json.loads(
        json.dumps(result)
    )
    assert R.finest_km(result) == 15.0


def test_the_density_at_jigsaw_s_points(tmp_path, monkeypatch):
    monkeypatch.setattr(_global_mesh, "DENSITY_CHUNK", 7)
    result = refined(region("circle", CIRCLE))
    points = random_points(30) * EARTH
    np.savetxt(tmp_path / "SaveVertices", points)
    assert R.write_density(tmp_path, result) == 30
    density = np.loadtxt(tmp_path / "SaveDensity")
    size = R.size_km(result, points / EARTH)
    assert np.allclose(density, (30.0 / size) ** 4)


# Nested refinements


OUTER = {"center_lat": 39.0, "center_lon": -100.0, "radius_km": 2500.0}
INNER = {"center_lat": 39.5, "center_lon": -105.5, "radius_km": 600.0}


def nested(inner=INNER, inner_resolution=10.0, more=()):
    child = {**region("circle", inner, inner_resolution)}
    if more:
        child["refinements"] = list(more)
    outer = {**region("circle", OUTER, 30.0), "refinements": [child]}
    return refined(outer)


def test_a_tree_is_flattened_parents_first():
    leaf = region("circle", {**INNER, "radius_km": 200.0}, 7680 / 1536)
    result = nested(more=[leaf])
    paths = [r["path"] for r in result["regions"]]
    assert paths == ["0", "0.0", "0.0.0"]
    assert [r["parent"] for r in result["regions"]] == [None, 0, 1]
    # Each grows to its parent's resolution
    targets = [r["target_km"] for r in result["regions"]]
    assert targets == [120.0, 30.0, 10.0]
    widths = [r["transition_km"] for r in result["regions"]]
    assert widths == pytest.approx([3000.0, 20 / 0.03, 5 / 0.03])
    assert R.label("0.0.1") == "refinements[0].refinements[0].refinements[1]"
    assert R.finest_km(result) == 5.0


def test_a_child_must_be_finer_than_its_parent():
    with pytest.raises(
        ValueError,
        match=r"refinements\[0\].refinements\[0\] is 30 km, "
        "which is not finer than its parent's 30 km",
    ):
        R.check_regions(nested(inner_resolution=30.0))


def test_a_child_that_fits_its_parent_passes():
    R.check_overlaps(nested())


def test_how_far_a_child_reaches_past_its_parent():
    # Concentric circles: the child's edge plus its transition, past the parent's
    concentric = {**OUTER, "radius_km": 1800.0}
    result = nested(inner=concentric)
    parent, child = result["regions"]
    expected = 1800.0 + child["transition_km"] - 2500.0
    assert R.overreach_km(child, parent) == pytest.approx(expected, abs=1.0)


@pytest.mark.parametrize(
    ("inner", "past"),
    [
        # Its transition crosses the parent's edge, and so does the child
        ({**OUTER, "radius_km": 2000.0}, "reaches 167 km past the core"),
        ({**INNER, "center_lon": -125.0}, "past the core of its parent, refinements"),
        # Touching the parent's edge from inside
        ({**OUTER, "radius_km": 2500.0}, "reaches 667 km past"),
    ],
)
def test_a_child_that_does_not_fit_its_parent_is_refused(inner, past):
    with pytest.raises(ValueError, match=past):
        R.check_overlaps(nested(inner=inner))


def test_siblings_inside_a_parent_must_not_overlap():
    first = region("circle", {**INNER, "center_lon": -101.0}, 10.0)
    second = region("circle", {**INNER, "center_lon": -99.0}, 10.0)
    parent = {**region("circle", OUTER, 30.0), "refinements": [first, second]}
    with pytest.raises(
        ValueError,
        match=r"transitions of refinements\[0\].refinements\[0\] and "
        r"refinements\[0\].refinements\[1\] overlap",
    ):
        R.check_overlaps(refined(parent))


def test_cousins_are_not_compared():
    """Their parents' cores are apart by both transitions, so they are too."""
    west = {**region("circle", {**OUTER, "center_lon": -150.0}, 30.0)}
    east = {**region("circle", {**OUTER, "center_lon": -40.0}, 30.0)}
    west["refinements"] = [region("circle", {**INNER, "center_lon": -150.0}, 10.0)]
    east["refinements"] = [region("circle", {**INNER, "center_lon": -40.0}, 10.0)]
    result = refined(west, east, background=60.0)
    R.check_regions(result)
    R.check_overlaps(result)


def test_the_size_is_continuous_across_a_child_s_edge():
    result = nested()
    child = result["regions"][1]
    middle = R.unit(INNER["center_lat"], INNER["center_lon"])
    distance = np.linspace(0, 4000, 8001) / EARTH
    for azimuth in (0.0, 1.5, 3.0):
        points = np.array([R._destination(middle, azimuth, d) for d in distance])
        size = R.size_km(result, points)
        steps = np.abs(np.diff(size)) / (EARTH * np.diff(distance))
        assert steps.max() <= R.MAX_GRADIENT * 1.01
        # The child's core, its transition to 30 km, the parent's core, and on
        assert size[0] == pytest.approx(10.0)
        edge = np.searchsorted(EARTH * distance, 600 + child["transition_km"])
        assert size[edge + 1] == pytest.approx(30.0)


def test_beyond_its_transition_a_child_leaves_the_size_to_its_parent():
    # A narrow ellipse reaches far along its major axis, so points across its
    # minor axis, past its transition, are near it but not in it
    parent_block = {**OUTER, "radius_km": 1000.0}
    child_block = {
        "center_lat": OUTER["center_lat"],
        "center_lon": OUTER["center_lon"],
        "semi_major_axis_km": 900.0,
        "semi_minor_axis_km": 200.0,
    }
    parent = {
        **region("circle", parent_block, 30.0),
        "refinements": [region("ellipse", child_block, 15.0)],
    }
    result = refined(parent)
    middle = R.unit(OUTER["center_lat"], OUTER["center_lon"])
    # Due east is across the minor axis: 1100 km is beyond the child's 700, in
    # the parent's transition, 100 km out
    point = R._destination(middle, math.pi / 2, 1100 / EARTH)
    assert R.size_km(result, [point])[0] == pytest.approx(30 + 90 * 100 / 3000)


def test_nested_zones_divide_the_points():
    result = nested()
    points = near("circle", OUTER, 40000, extra_km=4000.0)
    zones = dict(R.zones(result, points))
    assert list(zones) == [
        "core 0",
        "transition 0",
        "core 0.0",
        "transition 0.0",
        "background",
    ]
    assert (sum(zones.values()) == 1).all()
    size = R.size_km(result, points)
    assert np.allclose(size[zones["core 0"]], 30.0)
    assert np.allclose(size[zones["core 0.0"]], 10.0)
    inner = size[zones["transition 0.0"]]
    assert ((inner >= 10.0) & (inner <= 30.0)).all() and inner.size > 0


def test_the_fork_s_yaml_nests_the_refinements():
    block = R.config_mesh_block(nested())
    (outer,) = block["refinements"]
    assert outer["resolution"] == 30.0 and outer["radius"] == 2500.0
    (inner,) = outer["refinements"]
    assert inner == {
        "resolution": 10.0,
        "shape": "circle",
        "center_latitude": 39.5,
        "center_longitude": -105.5,
        "radius": 600.0,
    }


def test_a_child_that_fits_exactly_passes():
    """A 1500 + 1000 km child in a 2500 km core is short by rounding alone."""
    fit = refined(
        {
            **region("circle", {**OUTER, "radius_km": 2500.0}, 60.0),
            "refinements": [region("circle", {**OUTER, "radius_km": 1500.0}, 30.0)],
        },
        background=240.0,
    )
    parent, child = fit["regions"]
    assert child["transition_km"] == pytest.approx(1000.0)
    assert abs(R.overreach_km(child, parent)) < R.FIT_TOLERANCE_KM
    R.check_overlaps(fit)


def test_nested_start_points_have_none_in_transitions(tmp_path, icosahedron):
    faces = R.icosahedron_faces(icosahedron)
    R.write_points(tmp_path / "INIT.msh", all_points(faces, 4) * EARTH)
    outer = {**region("circle", {**OUTER, "radius_km": 5000.0}, 240.0)}
    outer["refinements"] = [region("circle", {**OUTER, "radius_km": 2400.0}, 120.0)]
    result = refined(outer, background=1920.0, scale=0.05)
    R.check_overlaps(result)
    start = R.start_points(tmp_path / "INIT.msh", icosahedron, result)
    size = R.size_km(result, start / np.linalg.norm(start, axis=1, keepdims=True))
    # Each resolution's own points, where the size is that resolution
    assert set(np.round(size, 6)) == {120.0, 240.0, 1920.0}
    every = {parts: all_points(faces, parts) for parts in (32, 64)}
    for resolution, parts in ((240.0, 32), (120.0, 64)):
        expected = np.isclose(R.size_km(result, every[parts]), resolution).sum()
        assert (size == resolution).sum() == expected > 0


# Whether a create_region cut may hold a region


def circle_region(lat, lon, radius):
    return {
        "shape": "circle",
        "block": {"center_lat": lat, "center_lon": lon, "radius_km": radius},
    }


def degrees_km(degrees):
    return math.radians(degrees) * R.EARTH_RADIUS_KM


@pytest.mark.parametrize(
    ("shape", "block", "holds"),
    [
        # Circles 10 degrees apart, whose radii add up to more or less than that
        (
            "circle",
            {"center_lat": 0, "center_lon": 10, "radius_km": degrees_km(6)},
            True,
        ),
        (
            "circle",
            {"center_lat": 0, "center_lon": 10, "radius_km": degrees_km(4)},
            False,
        ),
        # An ellipse is bounded by its semi-major axis, whatever its orientation
        (
            "ellipse",
            {
                "center_lat": 0,
                "center_lon": 10,
                "semi_major_axis_km": degrees_km(6),
                "semi_minor_axis_km": 100,
            },
            True,
        ),
        (
            "ellipse",
            {
                "center_lat": 0,
                "center_lon": 10,
                "semi_major_axis_km": degrees_km(4),
                "semi_minor_axis_km": 100,
            },
            False,
        ),
        # A polygon by the cap around its inside point through its vertices
        (
            "polygon",
            {
                "vertices": [[-2, 13], [2, 13], [2, 17], [-2, 17]],
                "inside_lat": 0,
                "inside_lon": 15,
            },
            False,
        ),
        (
            "polygon",
            {
                "vertices": [[-2, 3], [2, 3], [2, 17], [-2, 17]],
                "inside_lat": 0,
                "inside_lon": 10,
            },
            True,
        ),
        # One reaching a hemisphere away bounds nothing, so may hold it
        (
            "polygon",
            {
                "vertices": [[-10, 100], [10, 100], [10, 120], [-10, 120]],
                "inside_lat": 0,
                "inside_lon": 0,
            },
            True,
        ),
        # A channel by its latitudes
        ("channel", {"upper_lat": 10, "lower_lat": 4}, True),
        ("channel", {"upper_lat": 20, "lower_lat": 6}, False),
        ("channel", {"upper_lat": -6, "lower_lat": -20}, False),
    ],
)
def test_a_cut_may_hold_a_region(shape, block, holds):
    # A circle of 5 degrees at the equator and the prime meridian
    region = circle_region(0, 0, degrees_km(5))
    assert R.cut_may_hold(shape, block, region) is holds


def test_a_cut_touching_a_region_may_hold_it():
    region = circle_region(0, 0, degrees_km(5))
    touching = {"center_lat": 0, "center_lon": 10, "radius_km": degrees_km(5)}
    assert R.cut_may_hold("circle", touching, region)


def test_a_polygon_cut_whose_point_is_outside_may_hold_anything():
    # create_region cuts all but the polygon then, which is not bounded
    region = circle_region(-30, 60, 500)
    square = [[37, -103], [43, -103], [43, -97], [37, -97]]
    outside = {"vertices": square, "inside_lat": 40, "inside_lon": -90}
    inside = {"vertices": square, "inside_lat": 40, "inside_lon": -100}
    assert R.cut_may_hold("polygon", outside, region)
    assert not R.cut_may_hold("polygon", inside, region)


@pytest.mark.parametrize(
    ("shape", "block", "region", "holds"),
    [
        # Across the 180th meridian
        (
            "circle",
            {"center_lat": 0, "center_lon": 179, "radius_km": 300},
            circle_region(0, -179, 300),
            True,
        ),
        (
            "polygon",
            {
                "vertices": [[-2, 178], [2, 178], [2, -178], [-2, -178]],
                "inside_lat": 0,
                "inside_lon": 180,
            },
            circle_region(0, -179, 100),
            True,
        ),
        # Around a pole, by a polygon or a channel
        (
            "polygon",
            {
                "vertices": [[80, 0], [80, 90], [80, 180], [80, -90]],
                "inside_lat": 90,
                "inside_lon": 0,
            },
            circle_region(89, 45, 100),
            True,
        ),
        (
            "channel",
            {"upper_lat": 90, "lower_lat": 88},
            circle_region(85, 0, 400),
            True,
        ),
        (
            "channel",
            {"upper_lat": -60, "lower_lat": -90},
            circle_region(85, 0, 400),
            False,
        ),
    ],
)
def test_a_cut_across_the_antimeridian_or_a_pole(shape, block, region, holds):
    assert R.cut_may_hold(shape, block, region) is holds


# Bands of latitude


def band(lower, upper):
    return {"lower_lat": lower, "upper_lat": upper}


TROPICS = band(-23.0, 23.0)


@pytest.mark.parametrize(
    ("block", "pole", "reach_deg"),
    [
        (TROPICS, 1.0, 113.0),
        (band(-60.0, -10.0), -1.0, 80.0),
        (band(60.0, 90.0), 1.0, 30.0),
    ],
)
def test_a_band_is_held_by_the_cap_around_its_nearer_pole(block, pole, reach_deg):
    assert R.center("channel", block) == (0.0, 0.0, pole)
    assert R.reach_km("channel", block) == pytest.approx(
        EARTH * math.radians(reach_deg)
    )


@pytest.mark.parametrize(
    ("lat", "distance_deg"), [(0.0, -23.0), (20.0, -3.0), (30.0, 7.0), (-90.0, 67.0)]
)
def test_band_distances_are_along_the_meridian(lat, distance_deg):
    point = R.unit(lat, 37.0)
    expected = EARTH * math.radians(distance_deg)
    assert R.signed_distance("channel", TROPICS, point) == pytest.approx(expected)
    region = {"shape": "channel", "block": TROPICS}
    (many,) = R._signed_distances(region, np.array([point]))
    assert many == pytest.approx(expected)


def test_band_boundary_points_are_on_its_edges_but_not_at_a_pole():
    points = R.boundary_points("channel", TROPICS, 100.0)
    lats = {round(math.degrees(math.asin(p[2])), 9) for p in points}
    assert lats == {-23.0, 23.0}
    ring = 2 * math.pi * EARTH * math.cos(math.radians(23.0))
    assert len(points) == 2 * math.ceil(ring / 100.0)
    cap = R.boundary_points("channel", band(60.0, 90.0), 100.0)
    assert {round(math.degrees(math.asin(p[2])), 9) for p in cap} == {60.0}


@pytest.mark.parametrize(
    ("block", "width_deg"),
    [
        (TROPICS, 46.0),
        (band(60.0, 90.0), 60.0),
        (band(-90.0, -70.0), 40.0),
        # A cap past the equator is no wider than half the globe
        (band(-30.0, 90.0), 180.0),
    ],
)
def test_band_widths(block, width_deg):
    assert R.minimum_width_km("channel", block) == pytest.approx(
        EARTH * math.radians(width_deg)
    )


def band_region(block, resolution=30.0, children=()):
    entry = {"resolution_km": resolution, "channel": block}
    if children:
        entry["refinements"] = list(children)
    return entry


def test_bands_nest_with_room_for_their_transitions():
    inner = band_region(band(-15.0, 15.0), 30.0)
    refinement = refined(
        band_region(band(-40.0, 40.0), 60.0, [inner]), background=240.0
    )
    R.check_regions(refinement)
    R.check_overlaps(refinement)
    size = R.size_km(refinement, np.array([R.unit(lat, 0.0) for lat in (0, 39, 80)]))
    assert size[0] == pytest.approx(30.0) and size[1] == pytest.approx(60.0)
    assert size[2] > 60.0


def test_a_band_too_near_its_parent_s_edge_is_refused():
    inner = band_region(band(-10.0, 35.0), 30.0)
    refinement = refined(
        band_region(band(-40.0, 40.0), 60.0, [inner]), background=240.0
    )
    with pytest.raises(ValueError, match=r"reaches \d+ km past the core of its parent"):
        R.check_overlaps(refinement)


def test_sibling_bands_need_room_for_both_transitions():
    north = band_region(band(30.0, 90.0), 60.0)
    south = band_region(band(-90.0, -30.0), 60.0)
    R.check_overlaps(refined(north, south, background=120.0))
    close = band_region(band(-90.0, 25.0), 60.0)
    with pytest.raises(ValueError, match="The transitions of refinements"):
        R.check_overlaps(refined(north, close, background=120.0))


def test_a_shape_fits_in_a_band():
    child = {"resolution_km": 30.0, "circle": CIRCLE}
    refinement = refined(band_region(band(0.0, 80.0), 60.0, [child]), background=240.0)
    R.check_regions(refinement)
    R.check_overlaps(refinement)


def test_a_band_inside_another_shape_is_refused():
    cap = {"center_lat": 90.0, "center_lon": 0.0, "radius_km": 6000.0}
    child = band_region(band(70.0, 90.0), 30.0)
    refinement = refined(
        {"resolution_km": 60.0, "circle": cap, "refinements": [child]},
        background=240.0,
    )
    with pytest.raises(ValueError, match="a band can be inside only another band"):
        R.check_regions(refinement)


@pytest.mark.parametrize(
    ("shape", "block", "holds"),
    [
        ("channel", band(20.0, 30.0), True),
        ("channel", band(30.0, 40.0), False),
        ("circle", {"center_lat": 0.0, "center_lon": 0.0, "radius_km": 1000.0}, True),
        ("circle", {"center_lat": 60.0, "center_lon": 0.0, "radius_km": 1000.0}, False),
        # A polygon around more than a hemisphere bounds nothing
        (
            "polygon",
            {
                "vertices": [[60, -100], [60, 100], [70, 100], [70, -100]],
                "inside_lat": 0.0,
                "inside_lon": 0.0,
            },
            True,
        ),
    ],
)
def test_cuts_that_may_hold_a_band(shape, block, holds):
    region = {"shape": "channel", "block": TROPICS}
    assert R.cut_may_hold(shape, block, region) is holds


def test_bands_in_the_fork_s_configuration():
    refinement = refined(band_region(TROPICS, 30.0), background=120.0)
    (block,) = R.config_mesh_block(refinement)["refinements"]
    assert block == {
        "resolution": 30.0,
        "shape": "channel",
        "lower_latitude": -23.0,
        "upper_latitude": 23.0,
    }


def test_a_band_reaching_a_pole_has_no_edge_there():
    cap = band(20.0, 90.0)
    region = {"shape": "channel", "block": cap}
    near_pole = R.unit(85.0, 10.0)
    expected = EARTH * math.radians(-65.0)
    assert R.signed_distance("channel", cap, near_pole) == pytest.approx(expected)
    (many,) = R._signed_distances(region, np.array([near_pole]))
    assert many == pytest.approx(expected)
    south = band(-90.0, -20.0)
    assert R.signed_distance("channel", south, R.unit(-85.0, 0.0)) == pytest.approx(
        EARTH * math.radians(-65.0)
    )


def test_a_band_fits_in_a_polar_band_up_to_the_pole():
    child = band_region(band(50.0, 80.0), 30.0)
    refinement = refined(band_region(band(20.0, 90.0), 60.0, [child]), background=240.0)
    R.check_regions(refinement)
    R.check_overlaps(refinement)


def test_the_far_pole_of_a_band_s_cap_is_measured():
    refinement = refined(band_region(band(-30.0, 90.0), 15.0), background=240.0)
    (region,) = refinement["regions"]
    # The cap around the north pole reaches past the south pole
    poles = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    size = R.size_km(refinement, poles)
    distance = EARTH * math.radians(60.0)
    expected = 15.0 + (240.0 - 15.0) * min(1.0, distance / region["transition_km"])
    assert size == pytest.approx([15.0, expected])
