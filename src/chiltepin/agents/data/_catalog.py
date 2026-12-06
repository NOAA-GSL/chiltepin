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


def hour_rules(spec: List[Any]) -> List[Dict[str, Any]]:
    """Return a grid's hours, from the catalog, as rules by cycle hour.

    The catalog gives either ``[first, last, step]`` ranges, for every cycle,
    or a list of rules, each with ``ranges`` and the ``cycles`` they are of, or
    no ``cycles`` for any. The first whose cycles hold a cycle's hour is used. Each rule is returned as ``{"cycles": hours of the
    day or None for any, "hours": forecast hours}``.
    """
    if not spec or not isinstance(spec[0], dict):
        return [{"cycles": None, "hours": hours_of(spec)}]
    return [
        {
            "cycles": None if "cycles" not in rule else sorted(rule["cycles"]),
            "hours": hours_of(rule["ranges"]),
        }
        for rule in spec
    ]


def hours_at(grid: Dict[str, Any], cycle_hour: int) -> List[int]:
    """Return the forecast hours a grid has at a cycle hour, by its first rule of it."""
    for rule in grid["hours"]:
        if rule["cycles"] is None or cycle_hour in rule["cycles"]:
            return rule["hours"]
    return []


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
    """Whether a store still keeps a cycle's files, by the days' directories it keeps.

    A store such as NOMADS keeps a directory for each day, so one that keeps 2
    days has today's cycles and yesterday's, whatever their hours.
    """
    days = store["keeps_days"]
    return days is None or cycle.date() > now.date() - dt.timedelta(days=days)


def load(path: Path = CATALOG_FILE) -> Dict[str, Dict[str, Any]]:
    """Return the catalog, with its hours listed and its cycles parsed.

    The catalog is chiltepin's own, and its tests load it, so its structure is
    not checked here. Its templates are, as the templates a request gives will
    be.

    Raises
    ------
    ValueError
        If a template uses a name it may not.
    """
    raw = yaml.safe_load(Path(path).read_text())
    return {str(name): _source(str(name), source) for name, source in raw.items()}


def _source(name: str, source: Dict[str, Any]) -> Dict[str, Any]:
    """Return one source of the catalog, as ``plan()`` reads it."""
    grids = {}
    for grid, spec in source["grids"].items():
        for template in spec["files"]:
            check_template(template, f"The catalog's {name} {grid} file")
        grids[str(grid)] = {
            "description": spec.get("description", ""),
            "hours": hour_rules(spec["hours"]),
            "files": list(spec["files"]),
        }
    stores = {}
    for store, spec in source["stores"].items():
        locations = []
        for place in spec["locations"]:
            check_template(place["url"], f"The catalog's {name} {store} url")
            locations.append(
                {
                    "url": place["url"].rstrip("/"),
                    **{
                        key: None if key not in place else parse_cycle(str(place[key]))
                        for key in ("from", "until")
                    },
                }
            )
        stores[str(store)] = {
            "description": spec.get("description", ""),
            "keeps_days": spec.get("keeps_days"),
            "locations": locations,
        }
    return {
        "description": source.get("description", name),
        "format": source.get("format"),
        "cycles": sorted(source["cycles"]),
        "default_grid": source["default_grid"],
        "grids": grids,
        "stores": stores,
    }
