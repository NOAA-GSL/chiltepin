# SPDX-License-Identifier: Apache-2.0
"""Input data requests: their checks, and the files each one needs.

A request names a source, the run's cycles, whether it needs initial or
boundary conditions or both, and where they are staged. ``plan()`` checks it
against the catalog and lists every file, with where it is staged and the URL
or path of each store that may have it, without reaching any store. A request's
stores are the catalog's, by name, or its own, with a URL or a path template.
It imports only the standard library and chiltepin's own modules, so the agent
process can run it.
"""

import datetime as dt
import os
import urllib.parse
from typing import Any, Dict, List, Optional

from chiltepin.agents.data._catalog import (
    check_template,
    fill,
    format_cycle,
    hours_at,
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
# The keys of a store a request gives itself
STORE_KEYS = frozenset(("name", "url", "path", "file_names"))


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
        ``"lbcs"``), ``forecast_hour``, ``valid_time``, ``name``, ``format``,
        such as ``"grib2"``, the ``path`` it is staged at, and
        ``candidates``, the ``store`` and the ``url``, or for a store on disk
        the ``source_path``, of each store that may have it, in the order they
        are tried.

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
    output = _output_path(request.get("output_path"))
    stores = _stores(name, source, grid, request.get("stores"))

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
            unit = "hour" if offset == 1 else "hours"
            shift = f" {offset} {unit} before {format_cycle(cycle)}" if offset else ""
            raise ValueError(
                f"{name} runs at {runs}, so it has no cycle at "
                f"{format_cycle(source_cycle)}{shift}"
            )
        if source_cycle > now:
            raise ValueError(
                f"The {name} cycle {format_cycle(source_cycle)} has not run yet"
            )
        for role in roles:
            _check_hours(
                name, grid_name, grid, role, hours[role], source_cycle.hour, cycle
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
    name: str,
    grid_name: str,
    grid: Dict[str, Any],
    role: str,
    hours: List[int],
    cycle_hour: int,
    run: dt.datetime,
) -> None:
    """Check that the source's grid has every forecast hour a role needs.

    The hours are those of the source's cycles at ``cycle_hour``, since some
    sources, such as HRRR, run longer forecasts at some hours of the day.
    ``run`` is the run's initialization time, which the message names.
    """
    have = hours_at(grid, cycle_hour)
    lacking = [hour for hour in hours if hour not in have]
    if not lacking:
        return
    what = "initial conditions" if role == "ics" else "boundary conditions"
    # Name the cycle only if the hours depend on it
    by_cycle = any(rule["cycles"] is not None for rule in grid["hours"])
    of = f" from {cycle_hour:02d}Z" if by_cycle else ""
    if not have:
        reason = f"it has no forecasts{of}"
    elif any(hour > have[-1] for hour in lacking):
        reason = f"its forecasts{of} end at hour {have[-1]}"
        longer = [
            rule
            for rule in grid["hours"]
            if rule["cycles"] is not None and rule["hours"][-1] > have[-1]
        ]
        for rule in longer[:1]:
            at = ", ".join(f"{hour:02d}" for hour in rule["cycles"])
            reason += f", and those from {at}Z go to hour {rule['hours'][-1]}"
    else:
        steps = sorted({b - a for a, b in zip(have, have[1:])})
        reason = f"it has forecast hours every {' or '.join(map(str, steps))} hours"
    shown = ", ".join(map(str, lacking[:6])) + (", ..." if len(lacking) > 6 else "")
    raise ValueError(
        f"The {what} of the {format_cycle(run)} run need {name} {grid_name} "
        f"forecast hours {shown}, but "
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


def _stores(
    name: str, source: Dict[str, Any], grid: Dict[str, Any], value: Any
) -> List[Any]:
    """Return the stores to try, in order: those a request gives, or the catalog's.

    Each is the name of one of the catalog's stores, or a store the request
    gives itself, as a dict with a ``url`` or a ``path`` template, its
    ``name`` and its ``file_names``.
    """
    if value is None:
        return list(source["stores"])
    if not isinstance(value, list) or not value:
        raise ValueError(
            "stores must be a non-empty list of the catalog's store names, or "
            f"stores with a url or path, got {value!r}"
        )
    known = ", ".join(source["stores"])
    stores: List[Any] = []
    for number, wanted in enumerate(value, 1):
        if isinstance(wanted, dict):
            stores.append(_own_store(wanted, number, grid))
            continue
        store = _named(wanted, source["stores"])
        if store is None:
            raise ValueError(
                f"{name} has no store {wanted!r}. Its stores: {known}. A store "
                "of your own is a dict with a url or a path."
            )
        stores.append(store)
    names = [store if isinstance(store, str) else store["name"] for store in stores]
    if len({name.lower() for name in names}) != len(names):
        raise ValueError(f"stores names a store more than once: {names}")
    return stores


def _own_store(store: Dict[str, Any], number: int, grid: Dict[str, Any]) -> Dict:
    """Return a store a request gives itself, checked, with its defaults.

    It has a ``url``, starting with ``http://`` or ``https://``, or an
    absolute ``path``, of the directory of a cycle's files, as a template. Its
    ``file_names`` are templates of the names of a forecast hour's files, one
    for each the catalog has, by default the catalog's. It is named
    ``store <number>`` unless it gives a ``name``.
    """
    where = f"Store {number}"
    unknown = sorted(str(key) for key in store if key not in STORE_KEYS)
    if unknown:
        raise ValueError(
            f"{where} has unknown keys: {', '.join(unknown)}. A store has "
            f"{', '.join(sorted(STORE_KEYS))}"
        )
    kinds = [kind for kind in ("url", "path") if kind in store]
    if len(kinds) != 1:
        raise ValueError(
            f"{where} needs one of url and path, the directory of its files"
        )
    kind = kinds[0]
    template = store[kind]
    check_template(template, f"{where} {kind}")
    if kind == "url":
        if not template.startswith(("http://", "https://")):
            raise ValueError(f"{where} url must start with http:// or https://")
        parts = urllib.parse.urlsplit(template)
        if parts.username is not None or parts.password is not None:
            raise ValueError(
                f"{where} url must not hold a user name or password, which would "
                "be recorded in the result and the manifests"
            )
        place = template.rstrip("/")
    else:
        place = os.path.expanduser(template)
        if not os.path.isabs(place):
            raise ValueError(
                f"{where} path must be absolute, since it is read on the "
                f"service resource, got {template!r}"
            )
        place = os.path.normpath(place)
    label = store.get("name", f"store {number}")
    if not isinstance(label, str) or not label.strip():
        raise ValueError(f"{where} name must be a non-empty string, got {label!r}")
    names = store.get("file_names", grid["files"])
    if not isinstance(names, list) or len(names) != len(grid["files"]):
        raise ValueError(
            f"{where} file_names must be a list of {len(grid['files'])} file "
            f"name templates, one for each file of a forecast hour, got {names!r}"
        )
    for template in names:
        check_template(template, f"{where} file name")
        if "/" in template:
            raise ValueError(f"{where} file name {template!r} must not hold a /")
    return {"name": label.strip(), kind: place, "file_names": list(names)}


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
    stores: List[Any],
    output: str,
    now: dt.datetime,
) -> Dict[str, Any]:
    """Return the files of one cycle, and the stores that cannot have them."""
    # For each store that may have the cycle, its kind, the template of the
    # directory of its files, and those of its file names
    places: Dict[str, tuple] = {}
    skipped: Dict[str, str] = {}
    for store in stores:
        if isinstance(store, dict):
            if "url" in store:
                places[store["name"]] = ("url", store["url"], store["file_names"])
            else:
                places[store["name"]] = (
                    "source_path",
                    store["path"],
                    store["file_names"],
                )
            continue
        spec = source["stores"][store]
        place = location(spec, source_cycle)
        if place is None:
            skipped[store] = f"{store} has no files of {format_cycle(source_cycle)}"
        elif not kept(spec, source_cycle, now):
            skipped[store] = f"{store} keeps only the last {spec['keeps_days']} days"
        else:
            places[store] = ("url", place, grid["files"])
    files = []
    for role in roles:
        directory = os.path.join(output, format_cycle(cycle), role)
        for hour in hours[role]:
            for index, template in enumerate(grid["files"]):
                name = fill(template, source_cycle, hour)
                files.append(
                    {
                        "role": role,
                        "forecast_hour": hour,
                        "valid_time": (
                            source_cycle + dt.timedelta(hours=hour)
                        ).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "name": name,
                        "format": source["format"],
                        "path": os.path.join(directory, name),
                        "candidates": [
                            {
                                "store": store,
                                kind: (
                                    f"{fill(place, source_cycle, hour)}/"
                                    f"{fill(names[index], source_cycle, hour)}"
                                ),
                            }
                            for store, (kind, place, names) in places.items()
                        ],
                    }
                )
    return {
        "cycle": format_cycle(cycle),
        "source_cycle": format_cycle(source_cycle),
        "files": files,
        "skipped": skipped,
    }
