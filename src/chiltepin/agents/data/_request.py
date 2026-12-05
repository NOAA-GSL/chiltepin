# SPDX-License-Identifier: Apache-2.0
"""Input data requests: their checks, and the files each one needs.

A request names a source, the run's cycles, whether it needs initial or
boundary conditions or both, and where they are staged. ``plan()`` checks it
against the catalog and lists every file, with where it is staged and the URL
of each store that may have it, without reaching any store. It imports only the
standard library and chiltepin's own modules, so the agent process can run it.
"""

import datetime as dt
import os
from typing import Any, Dict, List, Optional

from chiltepin.agents.data._catalog import (
    fill,
    format_cycle,
    kept,
    location,
    parse_cycle,
)

ROLES = ("ics", "lbcs")
REQUEST_KEYS = frozenset(
    (
        "source",
        "grid",
        "yyyymmddhh",
        "first_cycle",
        "last_cycle",
        "cycle_frequency_hours",
        "ics_or_lbcs",
        "forecast_length",
        "lbc_interval_hours",
        "time_offset_hours",
        "output_path",
        "stores",
    )
)
_RANGE_KEYS = ("first_cycle", "last_cycle", "cycle_frequency_hours")
# More cycles than this in one request is almost surely a mistake in its range
MAX_CYCLES = 1000
# And more files than this, more than any run needs
MAX_FILES = 10000


def plan(
    request: Dict[str, Any], catalog: Dict[str, Dict[str, Any]], now: dt.datetime
) -> Dict[str, Any]:
    """Check a request and return the files it needs, by cycle.

    ``now`` is the current UTC time, which decides which cycles have run and
    which stores still keep them.

    Returns
    -------
    dict
        The request as checked, with its defaults filled in, and ``cycles``, a
        list with, for each cycle of the run, its ``cycle``, the
        ``source_cycle`` its files come from, ``files`` and ``skipped``, the
        stores not tried and why. Each file has its ``role`` (``"ics"`` or
        ``"lbcs"``), ``forecast_hour``, ``valid_time``, ``name``, the ``path``
        it is staged at, and ``candidates``, the ``store`` and ``url`` of each
        store that may have it, in the order they are tried.

    Raises
    ------
    ValueError
        If the request is not a dict, has an unknown key, misses a key it
        needs, or a value is invalid or does not fit the source: a cycle hour
        the source does not run at, a forecast hour its grid does not have, or
        a cycle that has not run yet.
    """
    if not isinstance(request, dict):
        raise ValueError(f"The request must be a dict, got {type(request).__name__}")
    unknown = sorted(str(key) for key in request if key not in REQUEST_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown request keys: {', '.join(unknown)}. "
            f"Valid keys: {', '.join(sorted(REQUEST_KEYS))}"
        )
    name, source = _source(request, catalog)
    wanted_grid = request.get("grid", source["default_grid"])
    grid_name = _named(wanted_grid, source["grids"])
    if grid_name is None:
        raise ValueError(
            f"{name} has no grid {wanted_grid!r}. Its grids: {', '.join(source['grids'])}"
        )
    grid = source["grids"][grid_name]
    roles = _roles(request.get("ics_or_lbcs"))
    offset = _whole(request, "time_offset_hours", 0, default=0)
    length = _whole(request, "forecast_length", 1)
    interval = _whole(request, "lbc_interval_hours", 1)
    if "lbcs" in roles:
        for key, value in (
            ("forecast_length", length),
            ("lbc_interval_hours", interval),
        ):
            if value is None:
                raise ValueError(f"A request for boundary conditions needs {key}")
        if length % interval:
            raise ValueError(
                f"forecast_length ({length}) must be a whole number of "
                f"lbc_interval_hours ({interval}), so the last boundary is at "
                "the end of the forecast"
            )
    hours = {"ics": [offset]}
    if "lbcs" in roles:
        hours["lbcs"] = list(range(offset + interval, offset + length + 1, interval))
    for role in roles:
        _check_hours(name, grid_name, grid, role, hours[role])
    output = _output_path(request.get("output_path"))
    stores = _stores(name, source, request.get("stores"))

    runs = _cycles(request)
    count = len(runs) * sum(len(hours[role]) for role in roles) * len(grid["files"])
    if count > MAX_FILES:
        raise ValueError(
            f"The request needs {count} files, more than the {MAX_FILES} one "
            "request may have. Ask for fewer cycles or boundary conditions."
        )
    cycles = []
    for cycle in runs:
        source_cycle = cycle - dt.timedelta(hours=offset)
        if source_cycle.hour not in source["cycles"]:
            runs = ", ".join(f"{hour:02d}Z" for hour in source["cycles"])
            shift = f" {offset} hours before {format_cycle(cycle)}" if offset else ""
            raise ValueError(
                f"{name} runs at {runs}, so it has no cycle at "
                f"{format_cycle(source_cycle)}{shift}"
            )
        if source_cycle > now:
            raise ValueError(
                f"The {name} cycle {format_cycle(source_cycle)} has not run yet"
            )
        cycles.append(
            _cycle_files(
                cycle, source_cycle, roles, hours, grid, source, stores, output, now
            )
        )

    checked: Dict[str, Any] = {
        "source": name,
        "grid": grid_name,
        "ics_or_lbcs": "both" if len(roles) == 2 else roles[0],
        "time_offset_hours": offset,
        "output_path": output,
        "stores": stores,
    }
    if "lbcs" in roles:
        checked.update(forecast_length=length, lbc_interval_hours=interval)
    return {**checked, "cycles": cycles}


def _source(request: Dict[str, Any], catalog: Dict[str, Dict[str, Any]]):
    """Return the source a request names, by its name in the catalog."""
    wanted = request.get("source", "GFS")
    name = _named(wanted, catalog)
    if name is not None:
        return name, catalog[name]
    raise ValueError(f"Unknown source {wanted!r}. Known sources: {', '.join(catalog)}")


def _roles(value: Any) -> List[str]:
    """Return the roles ``ics_or_lbcs`` asks for, ``ics`` before ``lbcs``."""
    if value is None:
        raise ValueError(
            "The request needs ics_or_lbcs: 'ics', 'lbcs' or 'both'. A global run "
            "needs only 'ics', and a limited-area run 'both'."
        )
    if isinstance(value, str):
        wanted = value.strip().lower()
        if wanted == "both":
            return list(ROLES)
        if wanted in ROLES:
            return [wanted]
    raise ValueError(f"ics_or_lbcs must be 'ics', 'lbcs' or 'both', got {value!r}")


def _whole(
    request: Dict[str, Any], key: str, low: int, default: Optional[int] = None
) -> Optional[int]:
    """Return a whole number of hours of a request, at least ``low``, or ``default``."""
    if key not in request:
        return default
    value = request[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        raise ValueError(
            f"{key} must be a whole number of hours, at least {low}, got {value!r}"
        )
    return value


def _check_hours(
    name: str, grid_name: str, grid: Dict[str, Any], role: str, hours: List[int]
) -> None:
    """Check that the source's grid has every forecast hour a role needs."""
    lacking = [hour for hour in hours if hour not in grid["hours"]]
    if not lacking:
        return
    what = "initial conditions" if role == "ics" else "boundary conditions"
    last = grid["hours"][-1]
    if any(hour > last for hour in lacking):
        reason = f"its forecasts end at hour {last}"
    else:
        steps = sorted({b - a for a, b in zip(grid["hours"], grid["hours"][1:])})
        reason = f"it has forecast hours every {' or '.join(map(str, steps))} hours"
    shown = ", ".join(map(str, lacking[:6])) + (", ..." if len(lacking) > 6 else "")
    raise ValueError(
        f"The {what} need {name} {grid_name} forecast hours {shown}, but "
        f"{reason}. Choose "
        "time_offset_hours, lbc_interval_hours and forecast_length that land "
        "on its hours."
    )


def _output_path(value: Any) -> str:
    """Return the absolute path data is staged under."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"The request needs output_path, the directory to stage the data in, got {value!r}"
        )
    return os.path.abspath(os.path.expanduser(value))


def _stores(name: str, source: Dict[str, Any], value: Any) -> List[str]:
    """Return the stores to try, in order: those a request names, or the catalog's."""
    if value is None:
        return list(source["stores"])
    if not isinstance(value, list) or not value:
        raise ValueError(
            f"stores must be a non-empty list of store names, got {value!r}"
        )
    known = ", ".join(source["stores"])
    stores = []
    for wanted in value:
        store = _named(wanted, source["stores"])
        if store is None:
            raise ValueError(f"{name} has no store {wanted!r}. Its stores: {known}")
        stores.append(store)
    if len(set(stores)) != len(stores):
        raise ValueError(f"stores names a store more than once: {value!r}")
    return stores


def _named(value: Any, names: Dict[str, Any]) -> Optional[str]:
    """Return the name in ``names`` that ``value`` is, in any case, or None."""
    if isinstance(value, str):
        for name in names:
            if name.lower() == value.strip().lower():
                return name
    return None


def _cycles(request: Dict[str, Any]) -> List[dt.datetime]:
    """Return the run's cycles: one ``yyyymmddhh``, or the range's."""
    ranged = [key for key in _RANGE_KEYS if key in request]
    if "yyyymmddhh" in request:
        if ranged:
            raise ValueError(
                f"Give either yyyymmddhh or {', '.join(_RANGE_KEYS)}, not both"
            )
        return [_cycle(request, "yyyymmddhh")]
    if not ranged:
        raise ValueError(
            "The request needs yyyymmddhh, the run's initialization time, or "
            f"{', '.join(_RANGE_KEYS)} for several runs"
        )
    missing = [key for key in _RANGE_KEYS if key not in request]
    if missing:
        raise ValueError(f"A range of cycles also needs {', '.join(missing)}")
    first = _cycle(request, "first_cycle")
    last = _cycle(request, "last_cycle")
    frequency = _whole(request, "cycle_frequency_hours", 1)
    if last < first:
        raise ValueError(
            f"last_cycle {format_cycle(last)} is before first_cycle {format_cycle(first)}"
        )
    span = int((last - first).total_seconds()) // 3600
    if span % frequency:
        raise ValueError(
            f"last_cycle {format_cycle(last)} is not a whole number of "
            f"{frequency}-hour steps after first_cycle {format_cycle(first)}"
        )
    count = span // frequency + 1
    if count > MAX_CYCLES:
        raise ValueError(
            f"The range has {count} cycles, more than the {MAX_CYCLES} one "
            "request may have"
        )
    return [first + dt.timedelta(hours=frequency * step) for step in range(count)]


def _cycle(request: Dict[str, Any], key: str) -> dt.datetime:
    """Return a cycle of a request, written as ``YYYYMMDDHH``, as text or a number."""
    value = request[key]
    text = (
        str(value) if isinstance(value, int) and not isinstance(value, bool) else value
    )
    try:
        return parse_cycle(text)
    except ValueError as e:
        raise ValueError(f"{key}: {e}") from None


def _cycle_files(
    cycle: dt.datetime,
    source_cycle: dt.datetime,
    roles: List[str],
    hours: Dict[str, List[int]],
    grid: Dict[str, Any],
    source: Dict[str, Any],
    stores: List[str],
    output: str,
    now: dt.datetime,
) -> Dict[str, Any]:
    """Return the files of one cycle, and the stores that cannot have them."""
    places: Dict[str, str] = {}
    skipped: Dict[str, str] = {}
    for store in stores:
        spec = source["stores"][store]
        place = location(spec, source_cycle)
        if place is None:
            skipped[store] = f"{store} has no files of {format_cycle(source_cycle)}"
        elif not kept(spec, source_cycle, now):
            skipped[store] = f"{store} keeps only the last {spec['keeps_days']} days"
        else:
            places[store] = place
    files = []
    for role in roles:
        directory = os.path.join(output, format_cycle(cycle), role)
        for hour in hours[role]:
            for template in grid["files"]:
                name = fill(template, source_cycle, hour)
                files.append(
                    {
                        "role": role,
                        "forecast_hour": hour,
                        "valid_time": (
                            source_cycle + dt.timedelta(hours=hour)
                        ).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "name": name,
                        "path": os.path.join(directory, name),
                        "candidates": [
                            {
                                "store": store,
                                "url": f"{fill(url, source_cycle, hour)}/{name}",
                            }
                            for store, url in places.items()
                        ],
                    }
                )
    return {
        "cycle": format_cycle(cycle),
        "source_cycle": format_cycle(source_cycle),
        "files": files,
        "skipped": skipped,
    }
