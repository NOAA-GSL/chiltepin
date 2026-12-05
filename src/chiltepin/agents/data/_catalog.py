# SPDX-License-Identifier: Apache-2.0
"""The catalog of input data sources: their grids, hours, files and stores.

The catalog is ``catalog.yaml`` beside this module. It imports only the
standard library and PyYAML, a dependency of chiltepin, so the agent process
can load it.
"""

import datetime as dt
import string
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

CATALOG_FILE = Path(__file__).with_name("catalog.yaml")

# The names a template may use, as SRW's fill_template names them
TEMPLATE_FIELDS = frozenset(
    ("yyyy", "mm", "dd", "hh", "yyyymmdd", "yyyymmddhh", "fcst_hr")
)

_CYCLE_FORMAT = "%Y%m%d%H"


def parse_cycle(text: str) -> dt.datetime:
    """Return the UTC time a ``YYYYMMDDHH`` string names.

    Raises
    ------
    ValueError
        If ``text`` is not ten digits naming a real hour.
    """
    if not (isinstance(text, str) and len(text) == 10 and text.isdigit()):
        raise ValueError(f"{text!r} is not a time written as YYYYMMDDHH")
    try:
        return dt.datetime.strptime(text, _CYCLE_FORMAT).replace(tzinfo=dt.timezone.utc)
    except ValueError:
        raise ValueError(f"{text!r} is not a real time written as YYYYMMDDHH") from None


def format_cycle(cycle: dt.datetime) -> str:
    """Return a time as ``YYYYMMDDHH``."""
    return cycle.strftime(_CYCLE_FORMAT)


def fill(template: str, cycle: dt.datetime, fcst_hr: int) -> str:
    """Fill a template with the cycle the files come from and a forecast hour."""
    return template.format(
        yyyy=cycle.strftime("%Y"),
        mm=cycle.strftime("%m"),
        dd=cycle.strftime("%d"),
        hh=cycle.strftime("%H"),
        yyyymmdd=cycle.strftime("%Y%m%d"),
        yyyymmddhh=cycle.strftime(_CYCLE_FORMAT),
        fcst_hr=fcst_hr,
    )


def check_template(template: Any, where: str) -> None:
    """Check that a template is a string using only the template names.

    Raises
    ------
    ValueError
        If it is not a string, cannot be parsed, or uses another name, a
        positional field, or a conversion.
    """
    if not isinstance(template, str) or not template:
        raise ValueError(f"{where} must be a non-empty string, got {template!r}")
    try:
        fields = list(string.Formatter().parse(template))
    except ValueError as e:
        raise ValueError(f"{where} is not a valid template: {e}") from None
    for _, name, _, conversion in fields:
        if name is None:
            continue
        if name not in TEMPLATE_FIELDS or conversion is not None:
            allowed = ", ".join(f"{{{field}}}" for field in sorted(TEMPLATE_FIELDS))
            raise ValueError(
                f"{where} uses {{{name}}}, but a template may only use {allowed}"
            )
    try:
        fill(template, dt.datetime(2000, 1, 1, tzinfo=dt.timezone.utc), 0)
    except (ValueError, TypeError) as e:
        raise ValueError(f"{where} has an invalid format: {e}") from None


def hours_of(ranges: List[List[int]]) -> List[int]:
    """Return the forecast hours that ``[first, last, step]`` ranges hold, in order."""
    hours = set()
    for first, last, step in ranges:
        hours.update(range(first, last + 1, step))
    return sorted(hours)


def location(store: Dict[str, Any], cycle: dt.datetime) -> Optional[str]:
    """Return the URL template of a store's files of a cycle, or None if it has none."""
    for place in store["locations"]:
        if place["from"] is not None and cycle < place["from"]:
            continue
        if place["until"] is not None and cycle > place["until"]:
            continue
        return place["url"]
    return None


def kept(store: Dict[str, Any], cycle: dt.datetime, now: dt.datetime) -> bool:
    """Whether a store still keeps a cycle's files, by how many days back it keeps."""
    days = store["keeps_days"]
    return days is None or cycle >= now - dt.timedelta(days=days)


def load(path: Path = CATALOG_FILE) -> Dict[str, Dict[str, Any]]:
    """Return the catalog, checked, with its cycles parsed.

    Raises
    ------
    ValueError
        If the catalog is not as ``catalog.yaml`` describes.
    """
    raw = yaml.safe_load(Path(path).read_text())
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"The catalog {path} has no sources")
    return {str(name): _source(str(name), source) for name, source in raw.items()}


def _mapping(value: Any, where: str, keys: set, required: set) -> Dict[str, Any]:
    """Check that a catalog entry is a mapping with known keys, and the required ones."""
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be a mapping, got {value!r}")
    unknown = sorted(str(key) for key in value if key not in keys)
    if unknown:
        raise ValueError(f"{where} has unknown keys: {', '.join(unknown)}")
    missing = sorted(required - set(value))
    if missing:
        raise ValueError(f"{where} needs {', '.join(missing)}")
    return value


def _hour(value: Any, where: str, low: int = 0, high: int = 23) -> int:
    """Check that a catalog value is a whole number within its bounds."""
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not low <= value <= high
    ):
        raise ValueError(
            f"{where} must be a whole number from {low} to {high}, got {value!r}"
        )
    return value


def _source(name: str, source: Any) -> Dict[str, Any]:
    """Check one source of the catalog."""
    where = f"The catalog's {name}"
    _mapping(
        source,
        where,
        {"description", "cycles", "default_grid", "grids", "stores"},
        {"cycles", "default_grid", "grids", "stores"},
    )
    cycles = source["cycles"]
    if not isinstance(cycles, list) or not cycles:
        raise ValueError(f"{where} cycles must be a list of hours")
    hours = sorted({_hour(hour, f"{where} cycle") for hour in cycles})
    grids = source["grids"]
    if not isinstance(grids, dict) or not grids:
        raise ValueError(f"{where} grids must be a mapping of grids")
    checked_grids = {
        str(grid): _grid(f"{where} grid {grid}", spec) for grid, spec in grids.items()
    }
    if source["default_grid"] not in checked_grids:
        raise ValueError(
            f"{where} default_grid {source['default_grid']!r} is not one of its grids"
        )
    stores = source["stores"]
    if not isinstance(stores, dict) or not stores:
        raise ValueError(f"{where} stores must be a mapping of stores")
    return {
        "description": source.get("description", name),
        "cycles": hours,
        "default_grid": source["default_grid"],
        "grids": checked_grids,
        "stores": {
            str(store): _store(f"{where} store {store}", spec)
            for store, spec in stores.items()
        },
    }


def _grid(where: str, grid: Any) -> Dict[str, Any]:
    """Check one grid of a source."""
    _mapping(grid, where, {"description", "hours", "files"}, {"hours", "files"})
    ranges = grid["hours"]
    if not isinstance(ranges, list) or not ranges:
        raise ValueError(f"{where} hours must be a list of [first, last, step] ranges")
    for hours in ranges:
        if not isinstance(hours, list) or len(hours) != 3:
            raise ValueError(
                f"{where} hours must be [first, last, step] ranges, got {hours!r}"
            )
        first, last, step = (
            _hour(value, f"{where} hours", 0, 10000) for value in hours
        )
        if last < first or step < 1:
            raise ValueError(f"{where} hours range {hours!r} holds no hour")
    files = grid["files"]
    if not isinstance(files, list) or not files:
        raise ValueError(f"{where} files must be a list of file name templates")
    for template in files:
        check_template(template, f"{where} file")
        if "/" in template:
            raise ValueError(
                f"{where} file {template!r} must be a file name, not a path"
            )
    return {
        "description": grid.get("description", ""),
        "hours": hours_of(ranges),
        "files": list(files),
    }


def _store(where: str, store: Any) -> Dict[str, Any]:
    """Check one store of a source."""
    _mapping(store, where, {"description", "keeps_days", "locations"}, {"locations"})
    days = store.get("keeps_days")
    if days is not None:
        _hour(days, f"{where} keeps_days", 1, 100000)
    places = store["locations"]
    if not isinstance(places, list) or not places:
        raise ValueError(f"{where} locations must be a list")
    checked = []
    for place in places:
        _mapping(place, f"{where} location", {"url", "from", "until"}, {"url"})
        check_template(place["url"], f"{where} url")
        bounds = {
            key: None if place.get(key) is None else parse_cycle(str(place[key]))
            for key in ("from", "until")
        }
        if None not in bounds.values() and bounds["until"] < bounds["from"]:
            raise ValueError(f"{where} location {place['url']} ends before it starts")
        checked.append({"url": place["url"].rstrip("/"), **bounds})
    return {
        "description": store.get("description", ""),
        "keeps_days": days,
        "locations": checked,
    }
