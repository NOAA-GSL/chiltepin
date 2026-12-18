# SPDX-License-Identifier: Apache-2.0
"""Helpers for running MPASSIT on a forecast's history and diagnostics files.

MPASSIT interpolates one time of an MPAS run, a history file and a
diagnostics file, to a regular grid, in WRF's form, which UPP reads. Its
variable lists name the fields it reads from each, and the target grid is a
map projection or a latitude-longitude grid. These helpers make the lists,
the target grid and uwtools' MPASSIT configuration. Only ``derive_grid()``,
``variables()`` and ``missing_values()`` need numpy and netCDF4, the ``mpas``
extra.
"""

import datetime as dt
import math
import os
import re
import threading
from pathlib import Path
from typing import Any

from chiltepin.agents.mpas import _variables

# The variable lists MPASSIT reads from its run directory, and the file each
# list's variables are read from
LISTS = _variables.FILES
# The value MPASSIT writes where the target grid is outside the mesh
MISSING_VALUE = -9999.0
# The target grid's projections, and the options of its namelist group
GRID_TYPES = ("lambert", "mercator", "polar", "lat-lon")
_GRID_NUMBERS = (
    "dx",
    "dy",
    "ref_lat",
    "ref_lon",
    "ref_x",
    "ref_y",
    "truelat1",
    "truelat2",
    "stand_lon",
    "pole_lat",
    "pole_lon",
)
GRID_KEYS = frozenset(("type", "nx", "ny", "is_regional", *_GRID_NUMBERS))
# The grid spacings, in degrees, a global grid's default is chosen from. Each
# divides 180, so the grid covers the globe in whole cells.
_GLOBAL_DEGREES = (0.125, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
_KM_PER_DEGREE = 111.19
# The sphere MPASSIT's target grid is on, in meters, which is not MPAS's, so
# the grid's cells are placed on this one. MPASSIT's ``EARTH_RADIUS_M``.
_EARTH_RADIUS_M = 6370000.0
# A Lambert conformal map is tangent at its center's latitude, and a mesh
# centered nearer the equator than this is not given one
_MIN_LATITUDE = 5.0
# netCDF4 cannot read files in two threads at once, so the reads, which the
# agent runs in threads to keep its event loop free, take turns
_NETCDF = threading.Lock()
_STAMP = re.compile(r"\.(\d{4}-\d\d-\d\d_\d\d\.\d\d\.\d\d)\.nc$")


def stamp(path: str) -> str:
    """Return the time an MPAS output file is named for.

    Parameters
    ----------
    path : str
        The file, such as ``history.2024-06-01_18.00.00.nc``

    Returns
    -------
    str
        The time, as in the name, such as ``2024-06-01_18.00.00``

    Raises
    ------
    ValueError
        If the name has no time.
    """
    match = _STAMP.search(os.path.basename(path))
    if match is None:
        raise ValueError(f"{path} is not named for a time, as MPAS names its files")
    return match.group(1)


def time_of(value: str) -> dt.datetime:
    """Return the time a stamp, as ``stamp()`` returns it, is for.

    Parameters
    ----------
    value : str
        The stamp, such as ``2024-06-01_18.00.00``

    Returns
    -------
    datetime.datetime
        The time
    """
    return dt.datetime.strptime(value, "%Y-%m-%d_%H.%M.%S")


def times(history: list[str], diagnostics: list[str]) -> list[dict[str, str]]:
    """Return the times a forecast wrote both a history and a diagnostics file.

    Parameters
    ----------
    history : list of str
        The forecast's history files
    diagnostics : list of str
        The forecast's diagnostics files

    Returns
    -------
    list of dict
        For each time, in order, its ``stamp``, ``history`` file and
        ``diagnostics`` file

    Raises
    ------
    ValueError
        If no time has both.
    """
    diag_at = {stamp(path): path for path in diagnostics}
    found = [
        {"stamp": stamp(path), "history": path, "diagnostics": diag_at[stamp(path)]}
        for path in history
        if stamp(path) in diag_at
    ]
    if not found:
        raise ValueError(
            "The forecast wrote no history file at the time of a diagnostics file, "
            "which MPASSIT reads together"
        )
    return sorted(found, key=lambda entry: entry["stamp"])


def output_name(when: str) -> str:
    """Return the name of the file MPASSIT writes for a time.

    Parameters
    ----------
    when : str
        The time's stamp, as ``stamp()`` returns it

    Returns
    -------
    str
        ``mpassit.<stamp>.nc``
    """
    return f"mpassit.{when}.nc"


def read_list(text: str) -> list[tuple[str, str]]:
    """Return the entries of an MPASSIT variable list.

    Parameters
    ----------
    text : str
        The list, with a variable on each line: its MPAS name, then the name
        it is written as

    Returns
    -------
    list of tuple
        Each entry's MPAS name and line, without blank lines
    """
    return [(line.split()[0], line) for line in text.splitlines() if line.strip()]


def variables(path: str) -> dict[str, tuple[str, ...]]:
    """Return the variables a netCDF file has, with the dimensions of each.

    Parameters
    ----------
    path : str
        The file

    Returns
    -------
    dict
        Each variable's name and the names of its dimensions

    Raises
    ------
    ValueError
        If it cannot be read.
    """
    from netCDF4 import Dataset

    try:
        with _NETCDF, Dataset(path) as data:
            return {name: tuple(var.dimensions) for name, var in data.variables.items()}
    except OSError as e:
        raise ValueError(f"{path} cannot be read: {e}") from None


def missing_values(path: str) -> dict[str, int]:
    """Return how many values MPASSIT left missing in each variable of a file.

    Parameters
    ----------
    path : str
        The file MPASSIT wrote

    Returns
    -------
    dict
        The count of each variable of two or more dimensions besides time
        that has any

    Raises
    ------
    ValueError
        If it cannot be read.
    """
    from netCDF4 import Dataset

    missing = {}
    try:
        with _NETCDF, Dataset(path) as data:
            data.set_auto_mask(False)
            for name, variable in data.variables.items():
                if variable.ndim >= 3:
                    count = int((variable[:] == MISSING_VALUE).sum())
                    if count:
                        missing[name] = count
    except OSError as e:
        raise ValueError(f"{path} cannot be read: {e}") from None
    return missing


def list_of(file: str, dimensions: tuple[str, ...]) -> str | None:
    """Return the MPASSIT list a variable of a file belongs in.

    Parameters
    ----------
    file : str
        ``"history"`` or ``"diagnostics"``
    dimensions : tuple of str
        The names of the variable's dimensions in the file

    Returns
    -------
    str or None
        For a history file, ``histlist_soil`` for a variable with soil layers,
        ``histlist_3d`` for one with vertical levels, and ``histlist_2d`` for the
        others. For a diagnostics file, ``diaglist``, or None for a variable with
        levels, which MPASSIT reads from it only as one level
    """
    levels = {"nSoilLevels", "nVertLevels", "nVertLevelsP1"} & set(dimensions)
    if file == "diagnostics":
        return None if levels else "diaglist"
    if "nSoilLevels" in levels:
        return "histlist_soil"
    if levels:
        return "histlist_3d"
    return "histlist_2d"


def filter_lists(
    parm: Path,
    history: dict[str, tuple[str, ...]],
    diagnostics: dict[str, tuple[str, ...]],
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Return MPASSIT's variable lists, with the variables of the run's files.

    MPASSIT stops on a variable its file does not have, and its lists are
    RRFS's, with variables that other physics and outputs do not write, or
    write in the other file. So each variable of a list goes in the list of the
    file that has it, by its dimensions there, the history file first, or is
    left out. The variables of the profile in ``_variables`` that UPP reads are
    added the same way, unless a list has them already, by their MPAS name or,
    of the ones the files have, their WRF name.

    Parameters
    ----------
    parm : Path
        The directory of MPASSIT's lists, its ``parm``
    history : dict
        The variables of the run's history files, with their dimensions, as
        ``variables()`` returns them
    diagnostics : dict
        The same for its diagnostics files

    Returns
    -------
    tuple of dict
        The lists, by name, as text, and the variables of each list the files
        lack, by name, for lists that have any. The profile's variables the
        files lack are under ``extra``

    Raises
    ------
    ValueError
        If ``parm`` lacks a list, or a list ends with no variable.
    """
    available = {"history": history, "diagnostics": diagnostics}
    parm_entries = {}
    for name in LISTS:
        try:
            parm_entries[name] = read_list((parm / name).read_text())
        except OSError:
            raise ValueError(f"MPASSIT's {name} is not in {parm}") from None

    def place(variable: str) -> str | None:
        for source, found in available.items():
            if variable in found:
                target = list_of(source, found[variable])
                if target is not None:
                    return target
        return None

    kept: dict[str, list[str]] = {name: [] for name in LISTS}
    dropped: dict[str, list[str]] = {}
    placed: set[str] = set()
    have_wrf: set[str] = set()
    for name, source in LISTS.items():
        for variable, line in parm_entries[name]:
            target = name if variable in available[source] else place(variable)
            if target is None:
                dropped.setdefault(name, []).append(variable)
            elif variable not in placed:
                kept[target].append(line)
                placed.add(variable)
                have_wrf.update(line.split()[1:2])
    lacking = []
    for wrf, mpas in _variables.PROFILE.items():
        if wrf in have_wrf or mpas in placed:
            continue
        target = place(mpas)
        if target is None:
            lacking.append(mpas)
            continue
        kept[target].append(f"{mpas}\t\t{wrf}")
        placed.add(mpas)
        have_wrf.add(wrf)
    lists: dict[str, str] = {}
    for name, source in LISTS.items():
        if not kept[name]:
            raise ValueError(
                f"The run's files have no variable for MPASSIT's {name}, which "
                f"MPASSIT reads from the {source} file"
            )
        lists[name] = "\n".join(kept[name]) + "\n"
    if lacking:
        dropped["extra"] = lacking
    return lists, dropped


def check_grid(grid: Any) -> dict[str, Any]:
    """Return a request's target grid, checked.

    Parameters
    ----------
    grid : Any
        The grid: its ``type``, one of ``GRID_TYPES``, its ``nx`` and ``ny``,
        the staggered points in each direction, which are one more than the
        cells, optionally ``is_regional``, and the numbers its projection
        needs, as MPASSIT's namelist names them, such as ``dx``, ``dy``,
        ``ref_lat``, ``ref_lon``, ``truelat1``, ``truelat2`` and ``stand_lon``

    Returns
    -------
    dict
        The grid

    Raises
    ------
    ValueError
        If it is not a dict, has another key, or a value is not of its kind.
    """
    if not isinstance(grid, dict):
        raise ValueError(f"target_grid must be a dict, got {type(grid).__name__}")
    unknown = sorted(str(key) for key in grid if key not in GRID_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown target_grid keys: {', '.join(unknown)}. Valid keys: "
            f"{', '.join(sorted(GRID_KEYS))}"
        )
    if grid.get("type") not in GRID_TYPES:
        raise ValueError(
            f"target_grid's type must be one of {', '.join(GRID_TYPES)}, got "
            f"{grid.get('type')!r}"
        )
    for key in ("nx", "ny"):
        value = grid.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 2:
            raise ValueError(
                f"target_grid's {key} must be a whole number of at least 2, "
                f"got {value!r}"
            )
    if not isinstance(grid.get("is_regional", True), bool):
        raise ValueError(
            f"target_grid's is_regional must be True or False, got "
            f"{grid['is_regional']!r}"
        )
    for key in _GRID_NUMBERS:
        value = grid.get(key, 0.0)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"target_grid's {key} must be a number, got {value!r}")
    for key in ("dx", "dy"):
        if grid.get(key, 1) <= 0:
            raise ValueError(f"target_grid's {key} must be positive, got {grid[key]!r}")
    # What MPASSIT needs of each projection, which it checks only once it runs
    if grid["type"] != "lat-lon":
        needed = ("dx", "dy", "ref_lat", "ref_lon", "truelat1")
        if grid["type"] != "mercator":
            needed += ("stand_lon",)
        missing = [key for key in needed if key not in grid]
        if missing:
            raise ValueError(f"A {grid['type']} target_grid needs {', '.join(missing)}")
    elif grid.get("is_regional", True):
        missing = [key for key in ("dx", "dy", "ref_lat", "ref_lon") if key not in grid]
        if missing:
            raise ValueError(
                f"A regional lat-lon target_grid needs {', '.join(missing)}, or "
                "is_regional set to False, for a global one"
            )
    else:
        # MPASSIT takes a global grid's spacing from nx and ny
        extra = [key for key in ("dx", "dy") if key in grid]
        if extra:
            raise ValueError(
                f"A global lat-lon target_grid takes no {', '.join(extra)}, since "
                "MPASSIT takes its spacing from nx and ny"
            )
        if "stand_lon" not in grid:
            raise ValueError("A global lat-lon target_grid needs stand_lon")
    if ("ref_x" in grid) != ("ref_y" in grid):
        raise ValueError("target_grid's ref_x and ref_y must be given together")
    return dict(grid)


def _lambert(lat: Any, lon: Any, lat0: float, lon0: float) -> tuple[Any, Any]:
    """Return points' place on a Lambert conformal map tangent at ``lat0``.

    Parameters
    ----------
    lat, lon : numpy.ndarray
        The points, in radians
    lat0, lon0 : float
        The map's center and tangent latitude, in radians

    Returns
    -------
    tuple of numpy.ndarray
        The points' x and y from the center, in meters
    """
    import numpy as np

    n = np.sin(lat0)
    scale = np.cos(lat0) * np.tan(np.pi / 4 + lat0 / 2) ** n / n
    rho = _EARTH_RADIUS_M * scale / np.tan(np.pi / 4 + lat / 2) ** n
    rho0 = _EARTH_RADIUS_M * scale / np.tan(np.pi / 4 + lat0 / 2) ** n
    theta = n * np.angle(np.exp(1j * (lon - lon0)))
    return rho * np.sin(theta), rho0 - rho * np.cos(theta)


def _covered(hit: Any) -> Any:
    """Return the lattice points a mesh's interior covers.

    A point is covered if it and its eight neighbors each have an interior
    cell's center nearest them or a neighbor. Spreading the marks fills the
    gaps between the cells' centers, which are not on the lattice, and
    taking them back at the edges keeps the covered points within the
    interior cells.

    Parameters
    ----------
    hit : numpy.ndarray
        Whether each lattice point has an interior cell's center nearest it

    Returns
    -------
    numpy.ndarray
        Whether each point is covered
    """
    import numpy as np

    def spread(mask: Any, combine: Any, start: Any) -> Any:
        """Combine each point with its eight neighbors, with the outside empty.

        Parameters
        ----------
        mask : numpy.ndarray
            The points' marks
        combine : callable
            ``numpy.logical_or`` to spread the marks, or ``numpy.logical_and``
            to take them back
        start : callable
            ``numpy.zeros_like`` or ``numpy.ones_like``, the value to start
            from, which ``combine`` leaves as it is

        Returns
        -------
        numpy.ndarray
            The combined marks
        """
        padded = np.pad(mask, 1)
        out = start(mask)
        for a in range(3):
            for b in range(3):
                out = combine(out, padded[a : a + mask.shape[0], b : b + mask.shape[1]])
        return out

    near = spread(hit, np.logical_or, np.zeros_like)
    return spread(near, np.logical_and, np.ones_like)


def _trim(covered: Any) -> tuple[int, int, int, int] | None:
    """Return a rectangle of a lattice that has only covered points.

    The edge with the most points that are not covered is trimmed, until none
    is left, so the rectangle is about as large as the covered points allow.

    Parameters
    ----------
    covered : numpy.ndarray
        Whether each point, by row, south to north, and column, west to east,
        is covered

    Returns
    -------
    tuple of int or None
        The rectangle's first row, the row after its last, its first column
        and the column after its last, or None if no rectangle of at least
        two rows and two columns has only covered points
    """
    south, north, west, east = 0, covered.shape[0], 0, covered.shape[1]
    while north - south >= 2 and east - west >= 2:
        out = ~covered[south:north, west:east]
        if not out.any():
            return south, north, west, east
        edges = {
            "south": out[0].sum(),
            "north": out[-1].sum(),
            "west": out[:, 0].sum(),
            "east": out[:, -1].sum(),
        }
        edge = max(edges, key=lambda name: edges[name])
        if edge == "south":
            south += 1
        elif edge == "north":
            north -= 1
        elif edge == "west":
            west += 1
        else:
            east -= 1
    return None


def derive_grid(init: str) -> dict[str, Any]:
    """Return the target grid a mesh's run is interpolated to by default.

    A regional mesh's is a Lambert conformal grid, tangent at the latitude of
    the center of the mesh's interior cells, at the mesh's finest spacing,
    the largest rectangle about that center that the interior cells cover,
    so it has no missing values and leaves out the boundary cells. A global
    mesh's is a global latitude-longitude grid, at the spacing, of those
    ``_GLOBAL_DEGREES`` lists, nearest the mesh's median spacing.

    Parameters
    ----------
    init : str
        The run's initial conditions, which have the mesh

    Returns
    -------
    dict
        The grid, as ``check_grid()`` takes it

    Raises
    ------
    ValueError
        If the file cannot be read, or its interior is too small for a grid.
    """
    import numpy as np
    from netCDF4 import Dataset

    try:
        with _NETCDF, Dataset(init) as data:
            lat = np.asarray(data["latCell"][:], dtype=float)
            lon = np.asarray(data["lonCell"][:], dtype=float)
            spacing = float(data["nominalMinDc"][0])
            median = float(np.median(np.asarray(data["dcEdge"][:])))
            mask = (
                np.asarray(data["bdyMaskCell"][:])
                if "bdyMaskCell" in data.variables
                else np.zeros(lat.shape, dtype=int)
            )
    except (OSError, IndexError, KeyError) as e:
        raise ValueError(f"The mesh of {init} cannot be read: {e}") from None
    if not mask.any():
        degrees = min(
            _GLOBAL_DEGREES, key=lambda d: abs(d - median / 1000 / _KM_PER_DEGREE)
        )
        return {
            "type": "lat-lon",
            "is_regional": False,
            "nx": round(360 / degrees) + 1,
            "ny": round(180 / degrees) + 1,
            "stand_lon": 0.0,
        }
    interior = mask == 0
    vectors = np.stack(
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    )[:, interior]
    center = vectors.mean(axis=1)
    center /= np.linalg.norm(center)
    lat0 = float(np.arcsin(center[2]))
    lon0 = float(np.arctan2(center[1], center[0]))
    if abs(np.degrees(lat0)) < _MIN_LATITUDE:
        raise ValueError(
            f"The mesh of {init} is centered at {np.degrees(lat0):.1f} degrees "
            f"latitude, too near the equator for a Lambert conformal grid. "
            "Give a target_grid"
        )
    x, y = _lambert(lat[interior], lon[interior], lat0, lon0)
    # A lattice of mass points about the center, at the spacing
    half_x = int(np.abs(x).max() // spacing) + 1
    half_y = int(np.abs(y).max() // spacing) + 1
    hit = np.zeros((2 * half_y + 1, 2 * half_x + 1), dtype=bool)
    hit[
        np.rint(y / spacing).astype(int) + half_y,
        np.rint(x / spacing).astype(int) + half_x,
    ] = True
    box = _trim(_covered(hit))
    if box is None:
        raise ValueError(
            f"The interior of the mesh of {init} is too small for a target grid. "
            "Give one as target_grid"
        )
    south, north, west, east = box
    degrees_lat0, degrees_lon0 = float(np.degrees(lat0)), float(np.degrees(lon0))
    return {
        "type": "lambert",
        # Staggered points, one more than the cells
        "nx": east - west + 1,
        "ny": north - south + 1,
        "dx": spacing,
        "dy": spacing,
        "truelat1": degrees_lat0,
        "truelat2": degrees_lat0,
        "stand_lon": degrees_lon0,
        "ref_lat": degrees_lat0,
        "ref_lon": degrees_lon0,
        # Where the center is, as MPASSIT counts the grid's cells, from 1
        "ref_x": float(half_x - west + 1),
        "ref_y": float(half_y - south + 1),
    }


def config_of(
    grid: dict[str, Any],
    files: dict[str, str],
    output: str,
    executable: str,
    rundir: str,
) -> dict[str, Any]:
    """Return uwtools' MPASSIT configuration for one time of a run.

    Parameters
    ----------
    grid : dict
        The target grid, as ``check_grid()`` returns it
    files : dict
        The ``grid`` file, the run's initial conditions, the ``history`` and
        ``diagnostics`` files, and the ``partition``, or None on one rank
    output : str
        The file to write, in the run directory
    executable : str
        MPASSIT
    rundir : str
        The directory to run it in

    Returns
    -------
    dict
        The configuration
    """
    config = {
        "grid_file_input_grid": files["grid"],
        "hist_file_input_grid": files["history"],
        "diag_file_input_grid": files["diagnostics"],
        "output_file": output,
        "interp_diag": True,
        "interp_hist": True,
        # In WRF's form, which UPP reads
        "wrf_mod_vars": True,
        "esmf_log": False,
        "target_grid_type": grid["type"],
        **{key: value for key, value in grid.items() if key != "type"},
    }
    if files.get("partition") is not None:
        config["block_decomp_file"] = files["partition"]
    return {
        "mpassit": {
            "execution": {"executable": executable, "mpicmd": "$PARSL_MPI_PREFIX"},
            "namelist": {"update_values": {"config": config}},
            "rundir": rundir,
        }
    }
