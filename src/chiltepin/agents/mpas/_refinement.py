# SPDX-License-Identifier: Apache-2.0
"""Refinement regions of a variable-resolution global MPAS mesh.

A refinement is a circle, an ellipse, a convex polygon or a band of latitude,
a ``channel``, on the sphere, with a resolution finer than the background's. Its shape is the fine core. Outside it
the mesh size grows back to the background's across a transition as wide as a
size gradient of ``MAX_GRADIENT / scale`` needs, as the ``hfun.py`` of the
``mpas_jigsaw`` repository has it:

- ``h = h_fine`` inside the shape, where the signed distance ``d`` to its
  boundary, negative inside, is at most 0;
- ``h = h_fine + (h_coarse - h_fine) s(d / w)`` across the transition, for
  ``0 < d < w``, with ``s`` linear or smoothstep;
- ``h = h_coarse`` beyond, and the size where regions meet is the smallest.

The transition width ``w`` is ``scale (h_coarse - h_fine) m / MAX_GRADIENT``,
where ``m`` is the profile's steepest slope, so the size changes by at most
``MAX_GRADIENT / scale`` per distance.

Distances are great-circle distances on a sphere of ``EARTH_RADIUS_KM``. An
ellipse is the fork's: its boundary at the azimuth ``t`` from its center,
clockwise from north, is at the distance ``a b / sqrt((b cos u)^2 + (a sin
u)^2)`` with ``u = t - orientation``, so its major axis points at the
orientation's azimuth, as ``create_region``'s does. A polygon's edges are great
circles. A band is between its ``lower_lat`` and ``upper_lat``, and a band
reaching a pole is a cap around it. The nearest point of a band's edge is along
the meridian, so its distances are exact.

Regions are passed around as dictionaries a request's JSON can hold:
``{"resolution_km", "division", "shape", "block", "transition_km"}``, with the
resolution at its icosahedral division, as ``refinement_of()`` makes them.

What checks a request uses only the standard library, so the agent can check a
request without numpy. Sizes on many points, the size grid JIGSAW reads, and
the points a mesh starts from need numpy, which the ``chiltepin[mpas]`` extra
installs where the tasks run.
"""

import math
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from chiltepin.agents.mpas import _global_mesh

EARTH_RADIUS_KM = 6371.229
# Largest change of mesh size per distance, as Duda's guidelines advise ("a
# few percent"), at a transition_scale of 1
MAX_GRADIENT = 0.03
# Steepest slope of each transition profile, over its average
PROFILE_SLOPES = {"linear": 1.0, "smoothstep": 30.0 / 16.0}
# Fewest cells across a region at its narrowest, as the fork requires
MIN_CELLS_ACROSS = 100
# Most levels of refinements: those of the background, and of theirs in turn
MAX_DEPTH = 5
# How far past its parent's core a child may reach, by rounding
FIT_TOLERANCE_KM = 1e-6
# The size grid's spacing: at most this, and at least this many points across
# the narrowest transition, but never finer than half the finest cells, and
# never with more than this many points
HFUN_MAX_SPACING_DEG = 0.1
HFUN_POINTS_PER_TRANSITION = 50
HFUN_MAX_POINTS = 1_000_000_000
# Relative error of the size grid against the exact size above which to warn
HFUN_ERROR_WARN = 0.01
# Points at which the size grid is checked, for each region
HFUN_CHECK_POINTS = 200_000
# Spacing of the boundary points the overlap of transitions is checked at, as a
# fraction of the narrowest transition, at most and at least this many
# kilometers. The distance changes by no more than the spacing between them.
OVERLAP_SPACING_FRACTION = 0.01
OVERLAP_MAX_SPACING_KM = 10.0
OVERLAP_MIN_SPACING_KM = 1.0
# Points an ellipse's boundary is swept at, evenly along it, the steps of the
# search for the nearest boundary point beside the nearest two, and points done
# at once
ELLIPSE_SWEEP = 256
ELLIPSE_SEARCH_STEPS = 40
ELLIPSE_CHUNK = 20_000
# Lines of the size grid written at once
HFUN_LONGITUDES_PER_BLOCK = 16
# Rows and columns of a tile of icosahedral points, made at once
SUBDIVISION_BLOCK = 64


# Vectors and distances, with only the standard library


def unit(lat_deg: float, lon_deg: float) -> Tuple[float, float, float]:
    """Return the unit vector of a latitude and longitude in degrees."""
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    return (
        math.cos(lat) * math.cos(lon),
        math.cos(lat) * math.sin(lon),
        math.sin(lat),
    )


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _normalized(a: Sequence[float]) -> Tuple[float, float, float]:
    length = math.sqrt(_dot(a, a))
    return (a[0] / length, a[1] / length, a[2] / length)


def _angle(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the angle between two unit vectors, accurately at any size."""
    return math.atan2(math.sqrt(_dot(_cross(a, b), _cross(a, b))), _dot(a, b))


def _destination(
    center: Sequence[float], azimuth: float, angle: float
) -> Tuple[float, float, float]:
    """Return the point ``angle`` radians from ``center`` along an azimuth.

    The azimuth is in radians clockwise from north. At a pole, north is taken
    as the direction of longitude 180, so that east is longitude 90.
    """
    north = (-center[0] * center[2], -center[1] * center[2], 1.0 - center[2] ** 2)
    if _dot(north, north) < 1e-24:
        north = (-1.0, 0.0, 0.0) if center[2] > 0 else (1.0, 0.0, 0.0)
    north = _normalized(north)
    east = _cross(north, center)
    direction = [
        math.cos(azimuth) * n + math.sin(azimuth) * e for n, e in zip(north, east)
    ]
    return _normalized(
        [math.cos(angle) * c + math.sin(angle) * d for c, d in zip(center, direction)]
    )


def _azimuth(center: Sequence[float], point: Sequence[float]) -> float:
    """Return the azimuth of ``point`` from ``center``, clockwise from north."""
    north = (-center[0] * center[2], -center[1] * center[2], 1.0 - center[2] ** 2)
    if _dot(north, north) < 1e-24:
        north = (-1.0, 0.0, 0.0) if center[2] > 0 else (1.0, 0.0, 0.0)
    north = _normalized(north)
    east = _cross(north, center)
    return math.atan2(_dot(point, east), _dot(point, north))


# Shapes


def _ellipse_radius(block: Dict[str, float], azimuth: float) -> float:
    """Return the distance in km from an ellipse's center to its boundary."""
    a, b = block["semi_major_axis_km"], block["semi_minor_axis_km"]
    u = azimuth - math.radians(block.get("orientation_degrees", 0.0))
    return a * b / math.sqrt((b * math.cos(u)) ** 2 + (a * math.sin(u)) ** 2)


def _vertices(block: Dict[str, Any]) -> List[Tuple[float, float, float]]:
    return [unit(lat, lon) for lat, lon in block["vertices"]]


def _polygon_center(block: Dict[str, Any]) -> Tuple[float, float, float]:
    vertices = _vertices(block)
    return _normalized([sum(v[k] for v in vertices) for k in range(3)])


def _band(block: Dict[str, Any]) -> Tuple[float, float]:
    """Return a band's lower and upper latitudes, in radians."""
    return math.radians(block["lower_lat"]), math.radians(block["upper_lat"])


def center(shape: str, block: Dict[str, Any]) -> Tuple[float, float, float]:
    """Return a shape's center as a unit vector: a polygon's is its vertices' mean.

    A band has none, so its center is the pole nearer to it, from which
    ``reach_km()`` is to its far edge: the cap they make holds it, as every
    shape's center and reach do.
    """
    if shape == "polygon":
        return _polygon_center(block)
    if shape == "channel":
        north = block["upper_lat"] + block["lower_lat"] >= 0
        return (0.0, 0.0, 1.0 if north else -1.0)
    return unit(block["center_lat"], block["center_lon"])


def polygon_convex(vertices: Sequence[Sequence[float]]) -> bool:
    """Whether ``[lat, lon]`` vertices, in order, make a convex spherical polygon.

    Each vertex must turn the same way, and the polygon must lie in the
    hemisphere around its vertices' mean, with no repeated or opposite
    vertices.
    """
    points = [unit(lat, lon) for lat, lon in vertices]
    if len(points) < 3:
        return False
    total = [sum(p[k] for p in points) for k in range(3)]
    if _dot(total, total) < 1e-20:
        return False
    middle = _normalized(total)
    sign = 0
    count = len(points)
    for i in range(count):
        a, b = points[i], points[(i + 1) % count]
        edge = _cross(a, b)
        if _dot(edge, edge) < 1e-20 or _dot(a, middle) <= 0.0:
            return False
        side = _dot(edge, middle)
        current = 1 if side > 0 else -1
        # Every edge turns the same way around the middle
        if side == 0.0 or (sign and current != sign):
            return False
        sign = current
        # Every other vertex is on the middle's side of the edge's great
        # circle, which a star or a polygon whose edges cross is not
        for k in range(count):
            if k in (i, (i + 1) % count):
                continue
            other = _dot(edge, points[k])
            if other == 0.0 or (other > 0) != (side > 0):
                return False
    return True


def _arc_distance(
    point: Sequence[float], a: Sequence[float], b: Sequence[float]
) -> float:
    """Return the angle from a point to the great-circle arc from a to b."""
    normal = _cross(a, b)
    length = math.sqrt(_dot(normal, normal))
    if length < 1e-15:
        return _angle(point, a)
    normal = [n / length for n in normal]
    side = _dot(point, normal)
    foot = [p - side * n for p, n in zip(point, normal)]
    foot_length = math.sqrt(_dot(foot, foot))
    if foot_length > 1e-15:
        foot = [f / foot_length for f in foot]
        # On the arc if it is between a and b, on their side of each other
        if _dot(_cross(a, foot), normal) >= 0 and _dot(_cross(foot, b), normal) >= 0:
            return abs(math.asin(max(-1.0, min(1.0, side))))
    return min(_angle(point, a), _angle(point, b))


def signed_distance(shape: str, block: Dict[str, Any], point: Sequence[float]) -> float:
    """Return the distance in km from a unit vector to a shape's boundary.

    It is negative inside the shape. It is exact for a circle and a polygon,
    and found by a search along the boundary for an ellipse.
    """
    if shape == "circle":
        here = unit(block["center_lat"], block["center_lon"])
        return EARTH_RADIUS_KM * _angle(here, point) - block["radius_km"]
    if shape == "channel":
        lower, upper = _band(block)
        lat = math.asin(max(-1.0, min(1.0, point[2])))
        # A band reaching a pole has no edge there
        north = -math.inf if upper >= math.pi / 2 else lat - upper
        south = -math.inf if lower <= -math.pi / 2 else lower - lat
        return EARTH_RADIUS_KM * max(north, south)
    if shape == "polygon":
        vertices = _vertices(block)
        middle = _polygon_center(block)
        count = len(vertices)
        nearest = min(
            _arc_distance(point, vertices[i], vertices[(i + 1) % count])
            for i in range(count)
        )
        inside = all(
            (_dot(_cross(vertices[i], vertices[(i + 1) % count]), point) > 0)
            == (_dot(_cross(vertices[i], vertices[(i + 1) % count]), middle) > 0)
            for i in range(count)
        )
        return EARTH_RADIUS_KM * nearest * (-1.0 if inside else 1.0)
    return _ellipse_distance(block, point)


def _ellipse_point(block: Dict[str, Any], azimuth: float) -> Tuple[float, float, float]:
    middle = unit(block["center_lat"], block["center_lon"])
    radius = _ellipse_radius(block, azimuth) / EARTH_RADIUS_KM
    return _destination(middle, azimuth, radius)


def _ellipse_azimuths(block: Dict[str, Any], count: int) -> List[float]:
    """Return ``count`` azimuths of boundary points evenly spaced along an ellipse.

    Points evenly spaced in azimuth leave long gaps at the ends of a narrow
    ellipse, so they are spaced by arc length, from a sweep 16 times finer.
    """
    fine = 16 * count
    azimuths = [2.0 * math.pi * k / fine for k in range(fine + 1)]
    trace = [_ellipse_point(block, azimuth) for azimuth in azimuths]
    lengths = [0.0]
    for k in range(fine):
        lengths.append(lengths[-1] + _angle(trace[k], trace[k + 1]))
    out, k = [], 0
    for n in range(count):
        target = lengths[-1] * n / count
        while lengths[k + 1] < target:
            k += 1
        t = (target - lengths[k]) / (lengths[k + 1] - lengths[k])
        out.append(azimuths[k] + t * (azimuths[k + 1] - azimuths[k]))
    return out


def _ellipse_distance(block: Dict[str, Any], point: Sequence[float]) -> float:
    """Return the signed distance in km from a point to an ellipse's boundary."""
    middle = unit(block["center_lat"], block["center_lon"])

    def gap(azimuth: float) -> float:
        return _angle(point, _ellipse_point(block, azimuth))

    # The nearest of boundary points evenly spaced along it, then a
    # golden-section search beside it
    sweep = _cached_azimuths(block)
    count = len(sweep)
    best = min(range(count), key=lambda k: gap(sweep[k]))
    low = sweep[best - 1] - (2.0 * math.pi if best == 0 else 0.0)
    high = sweep[(best + 1) % count] + (2.0 * math.pi if best == count - 1 else 0.0)
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(40):
        x1 = high - ratio * (high - low)
        x2 = low + ratio * (high - low)
        if gap(x1) < gap(x2):
            high = x2
        else:
            low = x1
    nearest = min(gap(0.5 * (low + high)), gap(sweep[best]))
    reach = EARTH_RADIUS_KM * _angle(middle, point)
    inside = reach <= _ellipse_radius(block, _azimuth(middle, point))
    return EARTH_RADIUS_KM * nearest * (-1.0 if inside else 1.0)


_AZIMUTH_CACHE: Dict[Tuple[float, ...], List[float]] = {}


def _cached_azimuths(block: Dict[str, Any]) -> List[float]:
    """Return an ellipse's sweep for the distance search, made once per ellipse."""
    key = (
        block["center_lat"],
        block["center_lon"],
        block["semi_major_axis_km"],
        block["semi_minor_axis_km"],
        block.get("orientation_degrees", 0.0),
    )
    if key not in _AZIMUTH_CACHE:
        _AZIMUTH_CACHE[key] = _ellipse_azimuths(block, ELLIPSE_SWEEP)
    return _AZIMUTH_CACHE[key]


def boundary_points(
    shape: str, block: Dict[str, Any], spacing_km: float
) -> List[Tuple[float, float, float]]:
    """Return points along a shape's boundary, at most ``spacing_km`` apart.

    A band's are along its edges, but none at a pole, where it has none.
    """
    if shape == "channel":
        points = []
        for lat in _band(block):
            if abs(lat) >= math.pi / 2:
                continue
            ring = EARTH_RADIUS_KM * math.cos(lat)
            steps = max(8, math.ceil(2 * math.pi * ring / spacing_km))
            points += [
                unit(math.degrees(lat), 360.0 * k / steps - 180.0) for k in range(steps)
            ]
        return points
    if shape == "polygon":
        vertices = _vertices(block)
        points = []
        for i, a in enumerate(vertices):
            b = vertices[(i + 1) % len(vertices)]
            angle = _angle(a, b)
            steps = max(1, math.ceil(EARTH_RADIUS_KM * angle / spacing_km))
            for k in range(steps):
                t = k / steps
                if angle < 1e-15:
                    points.append(a)
                    continue
                weight_a = math.sin((1 - t) * angle) / math.sin(angle)
                weight_b = math.sin(t * angle) / math.sin(angle)
                points.append(
                    _normalized([weight_a * p + weight_b * q for p, q in zip(a, b)])
                )
        return points
    middle = center(shape, block)
    if shape == "circle":
        radius = block["radius_km"]
        steps = max(8, math.ceil(2 * math.pi * radius / spacing_km))
        return [
            _destination(middle, 2 * math.pi * k / steps, radius / EARTH_RADIUS_KM)
            for k in range(steps)
        ]
    # An ellipse's perimeter is at most that of the circle of its major axis,
    # and its points are evenly spaced along it
    steps = max(8, math.ceil(2 * math.pi * block["semi_major_axis_km"] / spacing_km))
    return [
        _ellipse_point(block, azimuth) for azimuth in _ellipse_azimuths(block, steps)
    ]


def reach_km(shape: str, block: Dict[str, Any]) -> float:
    """Return the farthest distance in km of a shape's boundary from its center."""
    if shape == "circle":
        return float(block["radius_km"])
    if shape == "ellipse":
        return float(block["semi_major_axis_km"])
    if shape == "channel":
        lower, upper = _band(block)
        far = lower if center(shape, block)[2] > 0 else -upper
        return EARTH_RADIUS_KM * (math.pi / 2 - far)
    middle = center(shape, block)
    # A convex polygon's farthest point is a vertex
    return EARTH_RADIUS_KM * max(_angle(middle, v) for v in _vertices(block))


def minimum_width_km(shape: str, block: Dict[str, Any]) -> float:
    """Return a shape's width in km at its narrowest.

    A polygon's is the least, over its edges, of how far its farthest vertex is
    from the edge's great circle, as the fork measures it.
    """
    if shape == "circle":
        return 2.0 * block["radius_km"]
    if shape == "ellipse":
        return 2.0 * block["semi_minor_axis_km"]
    if shape == "channel":
        lower, upper = _band(block)
        # A band reaching a pole is a cap, as wide as its diameter
        if upper >= math.pi / 2:
            width = 2 * (math.pi / 2 - lower)
        elif lower <= -math.pi / 2:
            width = 2 * (math.pi / 2 + upper)
        else:
            width = upper - lower
        return EARTH_RADIUS_KM * min(width, math.pi)
    vertices = _vertices(block)
    widths = []
    for i, a in enumerate(vertices):
        b = vertices[(i + 1) % len(vertices)]
        normal = _normalized(_cross(a, b))
        farthest = max(abs(_dot(v, normal)) for v in vertices)
        widths.append(EARTH_RADIUS_KM * math.asin(min(1.0, farthest)))
    return min(widths)


# The refinement of a request


def snapped_km(resolution_km: float) -> Tuple[float, int]:
    """Return a resolution at its icosahedral division, and the division."""
    parts = _global_mesh.division(resolution_km)
    return _global_mesh.nominal_spacing_km(parts), parts


def transition_width_km(
    fine_km: float, coarse_km: float, scale: float, profile: str
) -> float:
    """Return how wide a transition from ``fine_km`` to ``coarse_km`` is."""
    return scale * (coarse_km - fine_km) * PROFILE_SLOPES[profile] / MAX_GRADIENT


def refinement_of(
    background_km: float,
    refinements: Sequence[Dict[str, Any]],
    profile: str = "linear",
    scale: float = 1.0,
) -> Dict[str, Any]:
    """Return the refinement a request describes, at the icosahedral divisions.

    ``refinements`` are a request's blocks, each with a ``resolution_km``, one
    shape, and optionally ``refinements`` of its own. The result is what the
    tasks take: the background's resolution and division, the profile and
    scale, and the regions, parents before their children, each with its
    ``path`` (``"0"``, ``"0.1"``: its place among the request's blocks), its
    ``parent`` (the index of its parent's region, or None) and the
    ``target_km`` its transition grows to: its parent's resolution, or the
    background's.
    """
    coarse, coarse_parts = snapped_km(background_km)
    regions: List[Dict[str, Any]] = []

    def add(blocks, parent, target, prefix):
        for number, refinement in enumerate(blocks):
            fine, parts = snapped_km(refinement["resolution_km"])
            ((shape, block),) = (
                (key, value)
                for key, value in refinement.items()
                if key not in ("resolution_km", "refinements")
            )
            index = len(regions)
            regions.append(
                {
                    "path": f"{prefix}{number}",
                    "parent": parent,
                    "resolution_km": fine,
                    "division": parts,
                    "shape": shape,
                    "block": dict(block),
                    "target_km": target,
                    "transition_km": transition_width_km(fine, target, scale, profile),
                }
            )
            add(refinement.get("refinements", ()), index, fine, f"{prefix}{number}.")

    add(refinements, None, coarse, "")
    return {
        "background_km": coarse,
        "background_division": coarse_parts,
        "profile": profile,
        "scale": scale,
        "regions": regions,
    }


def label(path: str) -> str:
    """Return how a request names a region: ``"0.1"`` is ``refinements[0].refinements[1]``."""
    return ".".join(f"refinements[{number}]" for number in path.split("."))


def check_regions(refinement: Dict[str, Any]) -> None:
    """Check each of a refinement's regions on its own, as the fork requires.

    This is cheap, so the agent checks every request. Whether regions'
    transitions meet, and children fit in their parents, is
    ``check_overlaps()``, which needs numpy and runs where the tasks do.

    Raises
    ------
    ValueError
        If a region is not finer than its parent, or the background, or is
        narrower than ``MIN_CELLS_ACROSS`` cells, or is a band inside another
        shape than a band, where it fits only in weak ways, as a polar band in
        a polygon around the pole.
    """
    regions = refinement["regions"]
    for region in regions:
        fine, target = region["resolution_km"], region["target_km"]
        name = label(region["path"])
        parent = None if region["parent"] is None else regions[region["parent"]]
        if (
            region["shape"] == "channel"
            and parent is not None
            and parent["shape"] != "channel"
        ):
            raise ValueError(
                f"{name} is a band of latitude inside {label(parent['path'])}, a "
                f"{parent['shape']}, and a band can be inside only another band. "
                "Make the region holding it a band too"
            )
        if fine >= target:
            whose = "the background's" if region["parent"] is None else "its parent's"
            raise ValueError(
                f"{name} is {fine:.4g} km, which is not finer than {whose} "
                f"{target:.4g} km"
            )
        width = minimum_width_km(region["shape"], region["block"])
        if width < MIN_CELLS_ACROSS * fine:
            raise ValueError(
                f"{name} is {width:.0f} km across at its narrowest, "
                f"{width / fine:.0f} cells of {fine:.4g} km, and a region needs at "
                f"least {MIN_CELLS_ACROSS} cells, {MIN_CELLS_ACROSS * fine:.0f} km"
            )


def check_overlaps(refinement: Dict[str, Any]) -> None:
    """Check that siblings' transitions do not meet, and children fit their parents.

    Siblings are regions of one parent, or of the background. Regions of
    different parents need no check, since their parents' cores are apart by
    both parents' transitions. A child fits if it and its transition are in
    its parent's core. Needs numpy.

    Raises
    ------
    ValueError
        If two siblings are closer than their transitions' widths together, or
        a child or its transition reaches past its parent's core.
    """
    meeting = meeting_siblings(refinement)
    if meeting:
        raise ValueError(meeting[0]["reason"])
    check_fits(refinement)


def check_fits(refinement: Dict[str, Any]) -> None:
    """Check that each child, with its transition, is inside its parent's core.

    Needs numpy.

    Raises
    ------
    ValueError
        If a child or its transition reaches past its parent's core.
    """
    regions = refinement["regions"]
    for child in regions:
        if child["parent"] is None:
            continue
        past = overreach_km(child, regions[child["parent"]])
        # A child that fits exactly is short by rounding alone
        if past > FIT_TOLERANCE_KM:
            raise ValueError(
                f"{label(child['path'])}, with its "
                f"{child['transition_km']:.0f} km transition, reaches "
                f"{past:.0f} km past the core of its parent, "
                f"{label(regions[child['parent']]['path'])}. A region and its "
                "transition must be inside its parent's core"
            )


def meeting_siblings(refinement: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Return the siblings whose transitions meet, in the order of their paths.

    Each is ``{"paths": [first, second], "reason": ...}``, the reason saying
    how far apart their shapes are and how far apart they need to be. Needs
    numpy.
    """
    regions = refinement["regions"]
    meeting = []
    for i, first in enumerate(regions):
        for j in range(i + 1, len(regions)):
            second = regions[j]
            if first["parent"] != second["parent"]:
                continue
            needed = first["transition_km"] + second["transition_km"]
            apart = separation_km(first, second, needed)
            if apart < needed:
                meeting.append(
                    {
                        "paths": [first["path"], second["path"]],
                        "reason": (
                            f"The transitions of {label(first['path'])} and "
                            f"{label(second['path'])} overlap: their shapes are "
                            f"{max(apart, 0.0):.0f} km apart, and their transitions "
                            f"are {first['transition_km']:.0f} and "
                            f"{second['transition_km']:.0f} km wide, so they need "
                            f"{needed:.0f} km"
                        ),
                    }
                )
    return meeting


def _cut_cap(shape: str, block: Dict[str, Any]) -> Optional[Tuple[Any, float]]:
    """Return the center and radius in radians of a cap holding a cut, or None.

    A create_region circle is its own cap, and its ellipse is in the circle of
    its semi-major axis. A polygon is in the cap around its inside point
    through its farthest vertex, if that cap is less than a hemisphere, since
    such a cap holds the great circle arcs between its points, and if the
    point is inside the polygon. A larger cap bounds nothing, and a point
    outside makes the cut all but the polygon, so they give None.
    """
    if shape in ("circle", "ellipse"):
        size = block["radius_km" if shape == "circle" else "semi_major_axis_km"]
        return unit(block["center_lat"], block["center_lon"]), size / EARTH_RADIUS_KM
    inside = unit(block["inside_lat"], block["inside_lon"])
    vertices = _vertices(block)
    reach = max(_angle(inside, v) for v in vertices)
    if reach >= math.pi / 2:
        return None
    # Within the cap, each edge turns the azimuth from the inside point by less
    # than half a turn, so the turns add up to a whole turn only around a point
    # inside the polygon
    azimuths = [_azimuth(inside, v) for v in vertices]
    turns = sum(
        math.remainder(azimuths[(k + 1) % len(azimuths)] - azimuths[k], 2 * math.pi)
        for k in range(len(azimuths))
    )
    return (inside, reach) if abs(turns) > math.pi else None


def cut_may_hold(shape: str, block: Dict[str, Any], region: Dict[str, Any]) -> bool:
    """Whether a create_region cut may hold part of a region's shape.

    Each is bounded, the region by the cap around its center through its
    farthest point, or a band by its latitudes, and the cut by ``_cut_cap()``,
    or a channel by its latitudes, so the answer is False only when the two
    are apart: a cut that is True may still miss the region.
    """
    if region["shape"] == "channel":
        return _band_may_meet(shape, block, region["block"])
    middle = center(region["shape"], region["block"])
    reach = (reach_km(region["shape"], region["block"]) + FIT_TOLERANCE_KM) / (
        EARTH_RADIUS_KM
    )
    if shape == "channel":
        lat = math.degrees(math.asin(max(-1.0, min(1.0, middle[2]))))
        spread = math.degrees(reach)
        return (
            lat - spread <= block["upper_lat"] and lat + spread >= (block["lower_lat"])
        )
    cap = _cut_cap(shape, block)
    return cap is None or _angle(cap[0], middle) <= cap[1] + reach


def _band_may_meet(shape: str, block: Dict[str, Any], band: Dict[str, Any]) -> bool:
    """Whether a create_region cut may hold part of a band, by their latitudes."""
    tolerance = math.degrees(FIT_TOLERANCE_KM / EARTH_RADIUS_KM)
    lower, upper = band["lower_lat"] - tolerance, band["upper_lat"] + tolerance
    if shape == "channel":
        return block["lower_lat"] <= upper and block["upper_lat"] >= lower
    cap = _cut_cap(shape, block)
    if cap is None:
        return True
    middle, radius = cap
    lat = math.degrees(math.asin(max(-1.0, min(1.0, middle[2]))))
    spread = math.degrees(radius)
    return lat - spread <= upper and lat + spread >= lower


def _sampling_km(width_km: float) -> float:
    """Return the spacing of the boundary points a check of a width samples."""
    return min(
        OVERLAP_MAX_SPACING_KM,
        max(OVERLAP_MIN_SPACING_KM, OVERLAP_SPACING_FRACTION * width_km),
    )


def _samples(region: Dict[str, Any], spacing_km: float) -> Any:
    """Return a region's boundary points at most ``spacing_km`` apart, with numpy."""
    import numpy as np

    if region["shape"] == "ellipse":
        return _ellipse_samples(region["block"], spacing_km)
    return np.array(boundary_points(region["shape"], region["block"], spacing_km))


def overreach_km(child: Dict[str, Any], parent: Dict[str, Any]) -> float:
    """Return how far a child and its transition reach past its parent's core.

    It is 0 or less if they fit. Every point of the transition is within its
    width of the child's boundary, and a distance changes no faster than the
    point moves, so it is the most, over the boundary, of the distance to the
    parent's boundary plus the transition's width, up to the sampling.
    Needs numpy.
    """
    points = _samples(child, _sampling_km(child["transition_km"]))
    distance = _signed_distances(parent, points)
    return float(distance.max()) + child["transition_km"]


def separation_km(
    first: Dict[str, Any], second: Dict[str, Any], needed: float
) -> float:
    """Return how far apart two regions' shapes are, if less than ``needed``.

    It is 0 if they meet, and at least ``needed`` if they are that far apart.
    Each boundary is sampled no farther apart than a hundredth of the narrower
    transition, between ``OVERLAP_MIN_SPACING_KM`` and
    ``OVERLAP_MAX_SPACING_KM``, and its points' distances to the other shape
    are exact, so the result is long by at most half that spacing. Points
    that cannot be within ``needed``, by their distance to the other shape's
    center, are not measured. Needs numpy.
    """
    import numpy as np

    centers = [np.array(center(r["shape"], r["block"])) for r in (first, second)]
    reaches = [reach_km(r["shape"], r["block"]) for r in (first, second)]
    gap = EARTH_RADIUS_KM * _angle(*centers) - sum(reaches)
    if gap >= needed:
        return gap
    spacing = _sampling_km(min(first["transition_km"], second["transition_km"]))
    nearest = needed
    for one, other, index in ((first, second, 1), (second, first, 0)):
        points = _samples(one, spacing)
        bound = EARTH_RADIUS_KM * _angles(points, centers[index]) - reaches[index]
        points = points[bound < nearest]
        if len(points):
            distance = _signed_distances(other, points)
            if (distance <= 0.0).any():
                return 0.0
            nearest = min(nearest, float(distance.min()))
    return nearest


def hfun_spacing_deg(refinement: Dict[str, Any]) -> float:
    """Return the spacing of the size grid, in degrees.

    It is the smaller of ``HFUN_MAX_SPACING_DEG`` and the narrowest transition
    over ``HFUN_POINTS_PER_TRANSITION``, but no smaller than half the finest
    cells, and no smaller than ``HFUN_MAX_POINTS`` allows. It divides 180
    degrees evenly.
    """
    regions = refinement["regions"]
    narrowest = min(region["transition_km"] for region in regions)
    finest = min(region["resolution_km"] for region in regions)
    degree_km = EARTH_RADIUS_KM * math.pi / 180.0
    spacing = min(
        HFUN_MAX_SPACING_DEG, narrowest / HFUN_POINTS_PER_TRANSITION / degree_km
    )
    spacing = max(spacing, 0.5 * finest / degree_km)
    # A whole number of rows at least as fine, within (2 r + 1) (r + 1) points
    rows = math.ceil(180.0 / spacing)
    most = math.floor((math.sqrt(1.0 + 8.0 * HFUN_MAX_POINTS) - 3.0) / 4.0)
    return 180.0 / min(rows, most)


def hfun_points(spacing_deg: float) -> int:
    """Return how many points the size grid of a spacing has."""
    rows = round(180.0 / spacing_deg)
    return (2 * rows + 1) * (rows + 1)


# Sizes on many points, with numpy


def _signed_distances(region: Dict[str, Any], points: Any, exact: bool = True) -> Any:
    """Return the signed distances in km of unit vectors to a region's shape.

    Without ``exact``, a distance inside an ellipse may be any negative number.
    """
    import numpy as np

    shape, block = region["shape"], region["block"]
    if shape == "circle":
        middle = np.array(center(shape, block))
        return EARTH_RADIUS_KM * _angles(points, middle) - block["radius_km"]
    if shape == "channel":
        lower, upper = _band(block)
        lat = np.arcsin(np.clip(np.asarray(points)[:, 2], -1.0, 1.0))
        # A band reaching a pole has no edge there
        north = np.full_like(lat, -np.inf) if upper >= math.pi / 2 else lat - upper
        south = np.full_like(lat, -np.inf) if lower <= -math.pi / 2 else lower - lat
        return EARTH_RADIUS_KM * np.maximum(north, south)
    if shape == "polygon":
        return _polygon_distances(block, points)
    return _ellipse_distances(block, points, exact)


def _angles(points: Any, vector: Any) -> Any:
    """Return the angles between unit vectors and one unit vector."""
    import numpy as np

    cross = np.cross(points, vector)
    return np.arctan2(np.linalg.norm(cross, axis=-1), points @ vector)


def _polygon_distances(block: Dict[str, Any], points: Any) -> Any:
    import numpy as np

    vertices = np.array(_vertices(block))
    middle = np.array(_polygon_center(block))
    count = len(vertices)
    nearest = np.full(len(points), np.inf)
    inside = np.ones(len(points), dtype=bool)
    for i in range(count):
        a, b = vertices[i], vertices[(i + 1) % count]
        normal = np.cross(a, b)
        normal /= np.linalg.norm(normal)
        side = points @ normal
        inside &= (side > 0) == (middle @ normal > 0)
        foot = points - side[:, None] * normal
        foot_length = np.linalg.norm(foot, axis=1)
        safe = foot_length > 1e-15
        foot[safe] /= foot_length[safe, None]
        on_arc = (
            safe & (np.cross(a, foot) @ normal >= 0) & (np.cross(foot, b) @ normal >= 0)
        )
        to_ends = np.minimum(_angles(points, a), _angles(points, b))
        to_arc = np.abs(np.arcsin(np.clip(side, -1.0, 1.0)))
        nearest = np.minimum(nearest, np.where(on_arc, to_arc, to_ends))
    return EARTH_RADIUS_KM * nearest * np.where(inside, -1.0, 1.0)


def _frame(middle: Any) -> Tuple[Any, Any]:
    """Return the north and east unit vectors at a point, as ``_destination``."""
    import numpy as np

    north = np.array(
        [-middle[0] * middle[2], -middle[1] * middle[2], 1 - middle[2] ** 2]
    )
    if north @ north < 1e-24:
        north = np.array([-1.0, 0.0, 0.0] if middle[2] > 0 else [1.0, 0.0, 0.0])
    north /= np.linalg.norm(north)
    return north, np.cross(north, middle)


def _ellipse_boundary(block: Dict[str, Any]) -> Any:
    """Return a function of azimuths giving an ellipse's boundary points, with numpy."""
    import numpy as np

    middle = np.array(unit(block["center_lat"], block["center_lon"]))
    north, east = _frame(middle)
    a, b = block["semi_major_axis_km"], block["semi_minor_axis_km"]
    orientation = math.radians(block.get("orientation_degrees", 0.0))

    def boundary(azimuth):
        u = azimuth - orientation
        radius = a * b / np.sqrt((b * np.cos(u)) ** 2 + (a * np.sin(u)) ** 2)
        angle = radius / EARTH_RADIUS_KM
        direction = (
            np.cos(azimuth)[..., None] * north + np.sin(azimuth)[..., None] * east
        )
        return np.cos(angle)[..., None] * middle + np.sin(angle)[..., None] * direction

    return boundary


def _ellipse_samples(block: Dict[str, Any], spacing_km: float) -> Any:
    """Return an ellipse's boundary points at most ``spacing_km`` apart, with numpy.

    They are evenly spaced along it, from a sweep 16 times finer, as
    ``boundary_points`` places them.
    """
    import numpy as np

    boundary = _ellipse_boundary(block)
    steps = max(8, math.ceil(2 * math.pi * block["semi_major_axis_km"] / spacing_km))
    fine = np.linspace(0.0, 2.0 * np.pi, 16 * steps + 1)
    trace = boundary(fine)
    length = np.concatenate(
        [
            [0.0],
            np.cumsum(
                np.arccos(np.clip(np.sum(trace[1:] * trace[:-1], axis=1), -1, 1))
            ),
        ]
    )
    return boundary(
        np.interp(np.linspace(0.0, length[-1], steps, endpoint=False), length, fine)
    )


def _ellipse_distances(block: Dict[str, Any], points: Any, exact: bool = True) -> Any:
    """Return signed distances to an ellipse, from a sweep and a search beside it.

    The boundary is swept at ``ELLIPSE_SWEEP`` points evenly spaced along it,
    since points evenly spaced in azimuth leave long gaps at the ends of a
    narrow ellipse. Beside each of the two nearest, the nearest boundary point
    is found by a golden-section search in azimuth, and the nearer is kept.
    Without ``exact``, points inside get -1, since only the sign matters there.
    """
    import numpy as np

    middle = np.array(unit(block["center_lat"], block["center_lon"]))
    north, east = _frame(middle)
    a, b = block["semi_major_axis_km"], block["semi_minor_axis_km"]
    orientation = math.radians(block.get("orientation_degrees", 0.0))
    boundary = _ellipse_boundary(block)
    reach = EARTH_RADIUS_KM * _angles(points, middle)
    azimuth = np.arctan2(points @ east, points @ north)
    u = azimuth - orientation
    radius = a * b / np.sqrt((b * np.cos(u)) ** 2 + (a * np.sin(u)) ** 2)
    inside = reach <= radius
    distance = np.full(len(points), -1.0)
    todo = np.arange(len(points)) if exact else np.flatnonzero(~inside)
    if todo.size == 0:
        return distance
    sweep = np.array(_cached_azimuths(block))
    below = np.roll(sweep, 1)
    below[0] -= 2.0 * np.pi
    above = np.roll(sweep, -1)
    above[-1] += 2.0 * np.pi
    samples = boundary(sweep)
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    for chunk in range(0, todo.size, ELLIPSE_CHUNK):
        rows = todo[chunk : chunk + ELLIPSE_CHUNK]
        part = points[rows]
        cosines = part @ samples.T
        nearest_two = np.argpartition(-cosines, 1, axis=1)[:, :2]
        found = np.full(len(part), -1.0)
        for column in range(2):
            index = nearest_two[:, column]
            low, high = below[index], above[index]
            x1 = high - ratio * (high - low)
            x2 = low + ratio * (high - low)
            f1 = np.sum(part * boundary(x1), axis=-1)
            f2 = np.sum(part * boundary(x2), axis=-1)
            for _ in range(ELLIPSE_SEARCH_STEPS):
                # Where x1 is nearer, the nearest point is in [low, x2], and
                # x1 is kept as its upper probe; else in [x1, high], keeping x2
                closer = f1 > f2
                high = np.where(closer, x2, high)
                low = np.where(closer, low, x1)
                kept_x = np.where(closer, x1, x2)
                kept_f = np.where(closer, f1, f2)
                new_x = np.where(
                    closer, high - ratio * (high - low), low + ratio * (high - low)
                )
                new_f = np.sum(part * boundary(new_x), axis=-1)
                x1 = np.where(closer, new_x, kept_x)
                f1 = np.where(closer, new_f, kept_f)
                x2 = np.where(closer, kept_x, new_x)
                f2 = np.where(closer, kept_f, new_f)
            here = np.maximum(np.maximum(f1, f2), cosines[np.arange(len(part)), index])
            found = np.maximum(found, here)
        nearest = EARTH_RADIUS_KM * np.arccos(np.clip(found, -1.0, 1.0))
        distance[rows] = np.where(inside[rows], -nearest, nearest)
    return distance


def _profile(t: Any, profile: str) -> Any:
    if profile == "smoothstep":
        return t**3 * (10.0 - 15.0 * t + 6.0 * t**2)
    return t


def size_km(refinement: Dict[str, Any], points: Any) -> Any:
    """Return the mesh size in km at unit vectors, an array of shape ``(n, 3)``.

    Each region's size grows from its resolution to its target across its
    transition. Beyond, a child's is infinite, so its parent's governs, and a
    top-level region's is the background's. The size is the smallest of them.
    Only points within reach of a region's transition are measured against
    it, so the cost is in the points near regions.
    """
    import numpy as np

    points = np.asarray(points, dtype=np.float64)
    size = np.full(len(points), float(refinement["background_km"]))
    for region in refinement["regions"]:
        fine, width = region["resolution_km"], region["transition_km"]
        coarse = region["target_km"]
        middle = np.array(center(region["shape"], region["block"]))
        reach = (reach_km(region["shape"], region["block"]) + width) / EARTH_RADIUS_KM
        bound = reach * 1.01 + 1e-3
        # A bound of the whole sphere holds every point, the far pole too
        near = (
            np.arange(len(points))
            if bound >= math.pi
            else np.flatnonzero(points @ middle > math.cos(bound))
        )
        if near.size == 0:
            continue
        distance = _signed_distances(region, points[near], exact=False)
        t = np.clip(distance / width, 0.0, 1.0)
        here = fine + (coarse - fine) * _profile(t, refinement["profile"])
        if region["parent"] is not None:
            here[distance >= width] = np.inf
        size[near] = np.minimum(size[near], here)
    return size


def _grid_vectors(longitudes: Any, latitudes: Any) -> Any:
    """Return the unit vectors of every pair of longitude and latitude, in radians."""
    import numpy as np

    lon, lat = np.meshgrid(longitudes, latitudes, indexing="ij")
    return np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1
    ).reshape(-1, 3)


def grid_axes(spacing_deg: float) -> Tuple[Any, Any]:
    """Return the size grid's longitudes and latitudes, in radians."""
    import numpy as np

    rows = round(180.0 / spacing_deg)
    return (
        np.linspace(-np.pi, np.pi, 2 * rows + 1),
        np.linspace(-0.5 * np.pi, 0.5 * np.pi, rows + 1),
    )


def write_hfun(path: Path, refinement: Dict[str, Any], spacing_deg: float) -> int:
    """Write the size grid JIGSAW reads, and return its number of points.

    It is the longitude-latitude grid ``create_hfun.py`` writes, with its values
    for each longitude in turn, written a few longitudes at a time.
    """
    import numpy as np

    longitudes, latitudes = grid_axes(spacing_deg)
    with open(path, "w", buffering=4 << 20) as grid:
        grid.write("MSHID=3;ellipsoid-grid\nNDIMS=2\n")
        grid.write(f"COORD=1;{longitudes.size}\n")
        np.savetxt(grid, longitudes, fmt="%.17g")
        grid.write(f"COORD=2;{latitudes.size}\n")
        np.savetxt(grid, latitudes, fmt="%.17g")
        grid.write(f"VALUE={longitudes.size * latitudes.size}; 1\n")
        for start in range(0, longitudes.size, HFUN_LONGITUDES_PER_BLOCK):
            block = longitudes[start : start + HFUN_LONGITUDES_PER_BLOCK]
            np.savetxt(
                grid, size_km(refinement, _grid_vectors(block, latitudes)), fmt="%.10g"
            )
    return longitudes.size * latitudes.size


def hfun_error(refinement: Dict[str, Any], spacing_deg: float, seed: int = 0) -> float:
    """Return the size grid's largest relative error near the regions.

    The grid's sizes, between grid points, are interpolated in longitude and
    latitude, as JIGSAW does, and compared with the exact sizes, at random
    points in each region's core and transition.
    """
    import numpy as np

    longitudes, latitudes = grid_axes(spacing_deg)
    step = math.radians(spacing_deg)
    random = np.random.default_rng(seed)
    worst = 0.0
    for region in refinement["regions"]:
        middle = np.array(center(region["shape"], region["block"]))
        reach = (
            reach_km(region["shape"], region["block"]) + region["transition_km"]
        ) / EARTH_RADIUS_KM
        points = _points_in_cap(random, middle, min(reach, math.pi), HFUN_CHECK_POINTS)
        lon = np.arctan2(points[:, 1], points[:, 0])
        lat = np.arcsin(np.clip(points[:, 2], -1.0, 1.0))
        i = np.clip(((lon - longitudes[0]) // step).astype(int), 0, longitudes.size - 2)
        j = np.clip(((lat - latitudes[0]) // step).astype(int), 0, latitudes.size - 2)
        u = (lon - longitudes[i]) / step
        v = (lat - latitudes[j]) / step
        corners = [
            size_km(refinement, _corner(longitudes[i + di], latitudes[j + dj]))
            for di, dj in ((0, 0), (1, 0), (0, 1), (1, 1))
        ]
        interpolated = (
            corners[0] * (1 - u) * (1 - v)
            + corners[1] * u * (1 - v)
            + corners[2] * (1 - u) * v
            + corners[3] * u * v
        )
        exact = size_km(refinement, points)
        worst = max(worst, float(np.max(np.abs(interpolated - exact) / exact)))
    return worst


def _corner(lon: Any, lat: Any) -> Any:
    import numpy as np

    return np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1
    )


def _points_in_cap(random: Any, middle: Any, angle: float, count: int) -> Any:
    """Return points spread evenly over the cap of an angle around a unit vector."""
    import numpy as np

    north, east = _frame(middle)
    cosine = random.uniform(math.cos(angle), 1.0, count)
    sine = np.sqrt(1.0 - cosine**2)
    azimuth = random.uniform(0.0, 2.0 * np.pi, count)
    return (
        cosine[:, None] * middle
        + (sine * np.cos(azimuth))[:, None] * north
        + (sine * np.sin(azimuth))[:, None] * east
    )


# The points a mesh starts from


def read_points(path: Path) -> Tuple[Any, Any]:
    """Return the points, and the triangles if any, of a JIGSAW mesh file."""
    import numpy as np

    lines = Path(path).read_text().splitlines()
    sections: Dict[str, Any] = {}
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith(("POINT=", "TRIA3=")):
            name, count = line.split("=")
            rows = lines[index + 1 : index + 1 + int(count)]
            sections[name] = np.array(
                [[float(v) for v in row.split(";")[:-1]] for row in rows]
            )
            index += int(count)
        index += 1
    triangles = sections.get("TRIA3")
    return sections["POINT"], None if triangles is None else triangles.astype(int)


def _slerp(a: Any, b: Any, t: Any) -> Any:
    """Return points the fraction ``t`` along the great circles from ``a`` to ``b``."""
    import numpy as np

    angle = np.arccos(np.clip(np.sum(a * b, axis=-1), -1.0, 1.0))
    sine = np.sin(angle)
    small = sine < 1e-15
    safe = np.where(small, 1.0, sine)
    weight_a = np.where(small, 1.0 - t, np.sin((1.0 - t) * angle) / safe)
    weight_b = np.where(small, t, np.sin(t * angle) / safe)
    out = weight_a[..., None] * a + weight_b[..., None] * b
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def _lattice(rows: Any, k_start: int = 0, k_stop: Any = None) -> Tuple[Any, Any]:
    """Return the rows ``L`` and columns ``k`` of a tile of a face's lattice.

    Row ``L`` has columns 0 to ``L``. The tile holds those from ``k_start`` to
    before ``k_stop``.
    """
    import numpy as np

    rows = np.asarray(rows)
    stops = rows + 1 if k_stop is None else np.minimum(rows + 1, k_stop)
    counts = np.maximum(stops - k_start, 0)
    layer = np.repeat(rows, counts)
    starts = np.repeat(np.cumsum(counts) - counts, counts)
    column = k_start + np.arange(layer.size) - starts
    return layer, column


def _mapped(face: Any, parts: int, layer: Any, column: Any) -> Any:
    """Return the points of rows and columns of a face's lattice on the sphere.

    The point of row ``L`` and column ``k`` has the weights ``((N - L) / N,
    (L - k) / N, k / N)`` of the face's corners ``A``, ``B`` and ``C``, mapped
    as ``sphtri_subdiv`` does: along the great circle from ``C`` to ``B`` to
    the point opposite ``A``, then from there toward ``A``.
    """
    import numpy as np

    weight_a = (parts - layer) / parts
    weight_b = (layer - column) / parts
    weight_c = column / parts
    rest = weight_b + weight_c
    along = np.where(
        rest > 0, weight_b + weight_a * weight_b / np.where(rest > 0, rest, 1), 0
    )
    count = layer.size
    opposite = _slerp(
        np.broadcast_to(face[2], (count, 3)),
        np.broadcast_to(face[1], (count, 3)),
        along,
    )
    out = _slerp(opposite, np.broadcast_to(face[0], (count, 3)), weight_a)
    out[weight_a == 1.0] = face[0]
    return out


def face_points(face: Any, parts: int, layers: Any) -> Any:
    """Return the points of whole rows of a face divided into ``parts``."""
    return _mapped(face, parts, *_lattice(layers))


def _ownership(faces: Any) -> List[Dict[str, bool]]:
    """Return which of its corners and edges each face makes the points of.

    Faces share their edges and corners. Each is made by the first face that
    has it, so a division's points are made once each.
    """
    import numpy as np

    corners: List[Any] = []
    ids = []
    for face in faces:
        row = []
        for vertex in face:
            for index, known in enumerate(corners):
                if np.allclose(known, vertex, atol=1e-9):
                    break
            else:
                corners.append(vertex)
                index = len(corners) - 1
            row.append(index)
        ids.append(row)
    corner_owner: Dict[int, int] = {}
    edge_owner: Dict[frozenset, int] = {}
    for number, (a, b, c) in enumerate(ids):
        for corner in (a, b, c):
            corner_owner.setdefault(corner, number)
        for edge in ((a, b), (b, c), (c, a)):
            edge_owner.setdefault(frozenset(edge), number)
    return [
        {
            "A": corner_owner[a] == number,
            "B": corner_owner[b] == number,
            "C": corner_owner[c] == number,
            "AB": edge_owner[frozenset((a, b))] == number,
            "BC": edge_owner[frozenset((b, c))] == number,
            "CA": edge_owner[frozenset((c, a))] == number,
        }
        for number, (a, b, c) in enumerate(ids)
    ]


def _owned(layer: Any, column: Any, parts: int, owns: Dict[str, bool]) -> Any:
    """Return which points of a face's lattice the face makes.

    Row 0 is corner ``A``, and row ``N`` is the edge from ``B`` (column 0) to
    ``C`` (column ``N``). Column 0 is the edge from ``A`` to ``B``, and column
    ``L`` the edge from ``C`` to ``A``.
    """
    at_a = layer == 0
    at_b = (layer == parts) & (column == 0)
    at_c = (layer == parts) & (column == parts)
    corner = at_a | at_b | at_c
    on_ab = (column == 0) & ~corner
    on_bc = (layer == parts) & ~corner
    on_ca = (column == layer) & ~corner
    inside = ~(corner | on_ab | on_bc | on_ca)
    return (
        inside
        | (at_a & owns["A"])
        | (at_b & owns["B"])
        | (at_c & owns["C"])
        | (on_ab & owns["AB"])
        | (on_bc & owns["BC"])
        | (on_ca & owns["CA"])
    )


def division_points(faces: Any, parts: int) -> Any:
    """Return every point of an icosahedron divided into ``parts``, once each."""
    import numpy as np

    out = []
    for face, owns in zip(faces, _ownership(faces)):
        layer, column = _lattice(np.arange(parts + 1))
        keep = _owned(layer, column, parts, owns)
        out.append(_mapped(face, parts, layer[keep], column[keep]))
    return np.concatenate(out)


def icosahedron_faces(path: Path) -> Any:
    """Return the 20 faces of an icosahedron file, as unit vectors, ``(20, 3, 3)``."""
    import numpy as np

    vertices, triangles = read_points(path)
    vertices = vertices / np.linalg.norm(vertices, axis=1, keepdims=True)
    return vertices[triangles]


def _near_any(middle: Any, reach: float, caps: Sequence[Tuple[Any, float]]) -> bool:
    """Whether the cap of ``reach`` around ``middle`` meets any of ``caps``."""
    return any(_angle(middle, c) <= reach + r for c, r in caps)


def core_points(
    faces: Any, parts: int, refinement: Dict[str, Any], resolution_km: float
) -> Any:
    """Return the points of an icosahedron divided into ``parts`` in the cores.

    Each face is made in tiles of ``SUBDIVISION_BLOCK`` rows and columns, and
    only tiles that come near a core of ``resolution_km`` are made. Of their
    points, those whose size is that resolution are kept, so the cost is in the
    cores, not the sphere. The points are unit vectors, each made once, since
    each shared edge and corner is made by one face.
    """
    import numpy as np

    caps = [
        (
            np.array(center(region["shape"], region["block"])),
            reach_km(region["shape"], region["block"]) / EARTH_RADIUS_KM,
        )
        for region in refinement["regions"]
        if math.isclose(region["resolution_km"], resolution_km)
    ]
    # The angle between neighboring points, with room to spare
    spacing = 1.2 * _angle(faces[0, 0], faces[0, 1]) / parts
    block = SUBDIVISION_BLOCK
    kept = []
    for face, owns in zip(faces, _ownership(faces)):
        middle = np.mean(face, axis=0)
        middle /= np.linalg.norm(middle)
        if not _near_any(middle, max(_angle(middle, v) for v in face) + spacing, caps):
            continue
        for first in range(0, parts + 1, block):
            rows = np.arange(first, min(first + block, parts + 1))
            last = int(rows[-1])
            for k_start in range(0, last + 1, block):
                # The tile's corners within the face's lattice bound its points,
                # which are within a little more than their reach of their middle
                corners = _mapped(
                    face,
                    parts,
                    np.array([max(first, k_start), first, last, last]),
                    np.array(
                        [
                            k_start,
                            min(k_start + block - 1, first),
                            k_start,
                            min(k_start + block - 1, last),
                        ]
                    ),
                )
                tile = np.mean(corners, axis=0)
                tile /= np.linalg.norm(tile)
                reach = max(_angle(tile, corner) for corner in corners)
                if not _near_any(tile, 1.2 * reach + 2 * spacing, caps):
                    continue
                layer, column = _lattice(rows, k_start, k_start + block)
                mine = _owned(layer, column, parts, owns)
                points = _mapped(face, parts, layer[mine], column[mine])
                size = size_km(refinement, points)
                kept.append(
                    points[np.isclose(size, resolution_km, rtol=1e-9, atol=0.0)]
                )
    if not kept:
        return np.zeros((0, 3))
    return np.concatenate(kept)


def start_points(
    background_init: Path, icosahedron: Path, refinement: Dict[str, Any]
) -> Any:
    """Return the points the mesh starts from, in km, on the sphere.

    The background's points, from ``sphtri_subdiv``'s file, where the size is
    the background's, and each refinement resolution's icosahedral points in
    its cores. None are in transitions, since JIGSAW keeps every point it
    starts from.
    """
    import numpy as np

    background, _ = read_points(background_init)
    radius = np.linalg.norm(background, axis=1, keepdims=True)
    size = size_km(refinement, background / radius)
    sets = [background[np.isclose(size, refinement["background_km"], rtol=1e-9)]]
    faces = icosahedron_faces(icosahedron)
    for resolution in sorted(
        {region["resolution_km"] for region in refinement["regions"]}
    ):
        parts = next(
            region["division"]
            for region in refinement["regions"]
            if region["resolution_km"] == resolution
        )
        sets.append(EARTH_RADIUS_KM * core_points(faces, parts, refinement, resolution))
    return np.concatenate(sets)


def write_points(path: Path, points: Any) -> None:
    """Write points as a JIGSAW mesh of points only, which JIGSAW starts from."""
    import numpy as np

    with open(path, "w") as out:
        out.write(f"MSHID=3;EUCLIDEAN-MESH\nNDIMS=3\nPOINT={len(points)}\n")
        np.savetxt(
            out,
            np.column_stack([points, np.zeros(len(points))]),
            fmt="%.17g;%.17g;%.17g;%d",
        )


def zones(refinement: Dict[str, Any], points: Any) -> Iterator[Tuple[str, Any]]:
    """Yield each zone's name and which points are in it.

    Each region, by its path, has a ``"core <path>"``, its shape less its
    children's shapes and transitions, where its resolution holds, and a
    ``"transition <path>"``. The rest is the ``"background"``. The zones
    divide the points.
    """
    import numpy as np

    regions = refinement["regions"]
    shapes, reaches = [], []
    for region in regions:
        distance = _signed_distances(region, points, exact=False)
        shapes.append(distance <= 0.0)
        reaches.append(distance < region["transition_km"])
    for index, region in enumerate(regions):
        children = np.zeros(len(points), dtype=bool)
        for other, child in enumerate(regions):
            if child["parent"] == index:
                children |= reaches[other]
        yield f"core {region['path']}", shapes[index] & ~children
        yield f"transition {region['path']}", reaches[index] & ~shapes[index]
    top = np.zeros(len(points), dtype=bool)
    for index, region in enumerate(regions):
        if region["parent"] is None:
            top |= reaches[index]
    yield "background", ~top


def config_mesh_block(refinement: Dict[str, Any]) -> Dict[str, Any]:
    """Return the ``mesh`` block of the fork's YAML for a refinement.

    Children are nested in their parents' ``refinements``, as the fork reads
    them.
    """
    fork_names = {
        "center_lat": "center_latitude",
        "center_lon": "center_longitude",
        "radius_km": "radius",
        "semi_major_axis_km": "semi_major",
        "semi_minor_axis_km": "semi_minor",
        "orientation_degrees": "orientation",
        "vertices": "vertices",
        "upper_lat": "upper_latitude",
        "lower_lat": "lower_latitude",
    }
    blocks: List[Dict[str, Any]] = []
    for region in refinement["regions"]:
        block: Dict[str, Any] = {
            "resolution": region["resolution_km"],
            "shape": region["shape"],
        }
        for key, value in region["block"].items():
            block[fork_names[key]] = value
        blocks.append(block)
    top = []
    for region, block in zip(refinement["regions"], blocks):
        if region["parent"] is None:
            top.append(block)
        else:
            blocks[region["parent"]].setdefault("refinements", []).append(block)
    return {
        "resolution": refinement["background_km"],
        "transition_profile": refinement["profile"],
        "transition_scale": refinement["scale"],
        "refinements": top,
    }


def finest_km(refinement: Dict[str, Any]) -> float:
    """Return the finest resolution of a refinement."""
    return min(region["resolution_km"] for region in refinement["regions"])


def density_code(refinement: Dict[str, Any]) -> str:
    """Return what grid.nc records of the density function: its parameters.

    The ``hfun.py`` of the ``mpas_jigsaw`` repository is recorded there; here
    it is the refinement this module's ``size_km`` makes the sizes from.
    """
    import json

    return (
        "# The mesh size of chiltepin.agents.mpas._refinement.size_km, for this\n"
        "# refinement, and the density (finest / size)^4\n"
        f"refinement = {json.dumps(refinement, indent=2, sort_keys=True)}\n"
    )


def config_text(
    refinement: Dict[str, Any], tools: Dict[str, str], hfun: Dict[str, Any]
) -> str:
    """Return the configuration grid.nc records, as the ``mpas_jigsaw`` YAML.

    The ``mesh`` block is the fork's, which its ``mesh_quality.py`` reads. The
    ``chiltepin`` block holds the refinement, which ``check_mesh`` reads back,
    the size grid and the tools' commits.
    """
    import yaml

    return yaml.safe_dump(
        {
            "mesh": config_mesh_block(refinement),
            "chiltepin": {
                "refinement": refinement,
                "hfun": hfun,
                **{name: str(commit) for name, commit in sorted(tools.items())},
            },
        },
        sort_keys=False,
    )


def write_density(directory: Path, refinement: Dict[str, Any]) -> int:
    """Write the density mkgrid reads, ``(finest / size)^4``, at JIGSAW's points.

    The points are read from ``SaveVertices`` a block at a time, and the
    number of them is returned.
    """
    import numpy as np

    finest = finest_km(refinement)
    count = 0
    with (
        open(directory / _global_mesh.VERTICES_FILE) as vertices,
        open(directory / _global_mesh.DENSITY_FILE, "w") as density,
    ):
        while True:
            lines = [
                line for _, line in zip(range(_global_mesh.DENSITY_CHUNK), vertices)
            ]
            if not lines:
                break
            points = np.loadtxt(lines, ndmin=2)
            points /= np.linalg.norm(points, axis=1, keepdims=True)
            np.savetxt(
                density, (finest / size_km(refinement, points)) ** 4, fmt="%.17g"
            )
            count += len(lines)
    return count
