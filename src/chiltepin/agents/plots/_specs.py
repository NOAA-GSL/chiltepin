# SPDX-License-Identifier: Apache-2.0
"""Read and check the maps the plot agent draws, from ``maps.yaml``.

``maps.yaml`` says what each map shades, its levels, colors and overlays, and
which messages of UPP's GRIB2 files its fields are. ``load()`` reads and checks
it, so a mistake in it fails before anything is drawn. ``levels()``,
``colors()`` and ``ticks()`` turn a map's settings into what matplotlib draws,
and ``CONVERSIONS`` holds the conversions of units the maps name.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import yaml

SPECS = Path(__file__).with_name("maps.yaml")
# The UPP files the fields are in
FILES = ("POSTTWO", "POSTPRS")
# The ecCodes keys a field's message can be found by, and the type each is
# read as. Code tables' keys, such as typeOfFirstFixedSurface, are read as
# numbers, which ecCodes would otherwise give as abbreviations.
KEYS: dict[str, type] = {
    "discipline": int,
    "parameterCategory": int,
    "parameterNumber": int,
    "typeOfFirstFixedSurface": int,
    "level": int,
    "topLevel": int,
    "bottomLevel": int,
    "stepType": str,
    "startStep": int,
}
_MAP_KEYS = frozenset(
    (
        "field",
        "vector",
        "minus",
        "convert",
        "title",
        "unit",
        "levels",
        "ticks",
        "colors",
        "wind",
        "contours",
        "hatches",
    )
)
_CONTOUR_KEYS = frozenset(
    ("field", "convert", "levels", "colors", "linewidths", "labels", "title", "unit")
)
_HATCH_KEYS = frozenset(("field", "convert", "levels", "hatch", "title", "unit"))
_COLOR_KEYS = frozenset(("cmap", "n", "index", "range", "repeat"))


def _k_to_f(values: np.ndarray) -> np.ndarray:
    """Kelvin to degrees Fahrenheit."""
    return (values - 273.15) * 9 / 5 + 32


def _k_to_c(values: np.ndarray) -> np.ndarray:
    """Kelvin to degrees Celsius."""
    return values - 273.15


def _ms_to_kt(values: np.ndarray) -> np.ndarray:
    """Meters per second to knots, by pygraf's factor."""
    return values * 1.9438


def _pa_to_hpa(values: np.ndarray) -> np.ndarray:
    """Pascals to hectopascals."""
    return values / 100


def _kgm2_to_in(values: np.ndarray) -> np.ndarray:
    """Kilograms per square meter of water to inches, by pygraf's factor."""
    return values * 0.03937


def _m_to_in(values: np.ndarray) -> np.ndarray:
    """Meters to inches, by pygraf's factor."""
    return values * 39.3701


def _m_to_mi(values: np.ndarray) -> np.ndarray:
    """Meters to miles."""
    return values / 1609.344


def _m_to_kft(values: np.ndarray) -> np.ndarray:
    """Meters to thousands of feet."""
    return values / 304.8


def _m_to_dm(values: np.ndarray) -> np.ndarray:
    """Meters to decameters."""
    return values / 10


def _vort_scale(values: np.ndarray) -> np.ndarray:
    """Vorticity, per second, in units of 1e-5 per second."""
    return values / 1e-5


def _vvel_scale(values: np.ndarray) -> np.ndarray:
    """Vertical velocity, in Pa/s, as pygraf shows it: upward and times 10."""
    return values * -10


CONVERSIONS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "k_to_f": _k_to_f,
    "k_to_c": _k_to_c,
    "ms_to_kt": _ms_to_kt,
    "pa_to_hpa": _pa_to_hpa,
    "kgm2_to_in": _kgm2_to_in,
    "m_to_in": _m_to_in,
    "m_to_mi": _m_to_mi,
    "m_to_kft": _m_to_kft,
    "m_to_dm": _m_to_dm,
    "vort_scale": _vort_scale,
    "vvel_scale": _vvel_scale,
}


def _number(value: Any) -> bool:
    """Whether a value is an int or float, and not a bool."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _whole(value: Any) -> bool:
    """Whether a value is an int, and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def levels(value: Any) -> np.ndarray:
    """Return contour levels from a map's ``levels``.

    Parameters
    ----------
    value : Any
        A list of numbers, ``{"arange": [start, stop, step]}``, or
        ``{"ranges": [[start, stop, step], ...]}``, numpy's ``arange`` of each,
        joined

    Returns
    -------
    numpy.ndarray
        The levels

    Raises
    ------
    ValueError
        If it is none of these, or its levels do not increase.
    """
    if isinstance(value, list) and value and all(_number(v) for v in value):
        result = np.asarray(value, dtype=float)
    elif isinstance(value, dict) and len(value) == 1:
        ((kind, ranges),) = value.items()
        if kind == "arange":
            ranges = [ranges]
        if (
            kind not in ("arange", "ranges")
            or not isinstance(ranges, list)
            or not ranges
        ):
            raise ValueError(f"levels must be a list, arange or ranges, got {value!r}")
        for each in ranges:
            if (
                not isinstance(each, list)
                or len(each) != 3
                or not all(_number(v) for v in each)
                or each[2] <= 0
            ):
                raise ValueError(
                    f"Each range of levels must be [start, stop, step] with a "
                    f"positive step, got {each!r}"
                )
        result = np.concatenate([np.arange(*each, dtype=float) for each in ranges])
    else:
        raise ValueError(f"levels must be a list, arange or ranges, got {value!r}")
    if result.size == 0 or np.any(np.diff(result) <= 0):
        raise ValueError(f"levels must increase, got {value!r}")
    return result


def ticks(values: np.ndarray, every: int) -> np.ndarray:
    """Return the colorbar's labeled values, as pygraf picks them.

    Parameters
    ----------
    values : numpy.ndarray
        The map's levels
    every : int
        Every ``every`` from the first level if positive, every level if 0, or
        every ``-every``-th level if negative

    Returns
    -------
    numpy.ndarray
        The values, rounded to 4 decimals
    """
    if every > 0:
        result = np.arange(values.min(), values.max() + 1, every)
    elif every == 0:
        result = values
    else:
        result = values[::-every]
    return np.around(result, 4)


def _check_color(piece: Any, where: str) -> None:
    """Check one piece of a map's colors.

    Raises
    ------
    ValueError
        If it is not a colormap's piece or a list of hex colors.
    """
    if isinstance(piece, dict) and set(piece) == {"hex"}:
        hexes = piece["hex"]
        if (
            not isinstance(hexes, list)
            or not hexes
            or not all(
                isinstance(h, str) and len(h) == 7 and h.startswith("#") for h in hexes
            )
        ):
            raise ValueError(f"{where}: hex must be a list of #rrggbb, got {hexes!r}")
        return
    if not isinstance(piece, dict) or not set(piece) <= _COLOR_KEYS:
        raise ValueError(
            f"{where}: each piece of colors must be {{hex}} or have only "
            f"{', '.join(sorted(_COLOR_KEYS))}, got {piece!r}"
        )
    if not isinstance(piece.get("cmap"), str) or not (
        _whole(piece.get("n")) and piece["n"] > 0
    ):
        raise ValueError(
            f"{where}: a colormap's piece needs a cmap and n, got {piece!r}"
        )
    if ("index" in piece) == ("range" in piece):
        raise ValueError(
            f"{where}: a colormap's piece needs index or range, got {piece!r}"
        )
    if "index" in piece:
        index = piece["index"]
        if (
            not isinstance(index, list)
            or not index
            or not all(_whole(i) for i in index)
        ):
            raise ValueError(
                f"{where}: index must be a list of integers, got {index!r}"
            )
    else:
        span = piece["range"]
        if (
            not isinstance(span, list)
            or len(span) != 3
            or not all(_whole(i) for i in span)
            or span[2] == 0
            or not range(*span)
        ):
            raise ValueError(
                f"{where}: range must be [start, stop, step] of integers with some "
                f"colors, got {span!r}"
            )
    repeat = piece.get("repeat", 1)
    if not _whole(repeat) or repeat < 1:
        raise ValueError(f"{where}: repeat must be a positive integer, got {repeat!r}")


def _count(pieces: list[dict[str, Any]]) -> int:
    """Return how many colors a map's checked colors make."""
    total = 0
    for piece in pieces:
        if "hex" in piece:
            total += len(piece["hex"])
        else:
            index = piece.get("index") or range(*piece["range"])
            total += len(index) * piece.get("repeat", 1)
    return total


def colors(pieces: list[dict[str, Any]]) -> np.ndarray:
    """Return the RGBA colors of a map's checked colors.

    Parameters
    ----------
    pieces : list of dict
        The map's ``colors``

    Returns
    -------
    numpy.ndarray
        One row of RGBA for each color, in order
    """
    from matplotlib import colormaps
    from matplotlib.colors import to_rgba_array

    rows = []
    for piece in pieces:
        if "hex" in piece:
            rows.append(to_rgba_array(piece["hex"]))
            continue
        index = piece.get("index") or list(range(*piece["range"]))
        resampled = colormaps[piece["cmap"]].resampled(piece["n"])
        rows.append(np.repeat(resampled(index), piece.get("repeat", 1), axis=0))
    return np.concatenate(rows)


def _check_levels(value: Any, where: str) -> np.ndarray:
    """Return a checked ``levels``, with where it is in the message."""
    try:
        return levels(value)
    except ValueError as e:
        raise ValueError(f"{where}: {e}") from None


def _check_convert(entry: dict[str, Any], where: str) -> None:
    """Check that a conversion is one of ``CONVERSIONS``, if one is named."""
    if "convert" in entry and entry["convert"] not in CONVERSIONS:
        raise ValueError(
            f"{where}: convert must be one of {', '.join(sorted(CONVERSIONS))}, "
            f"got {entry['convert']!r}"
        )


def _check_text(entry: dict[str, Any], keys: tuple[str, ...], where: str) -> None:
    """Check that each of ``keys`` the entry has is a non-empty string."""
    for key in keys:
        if key in entry and (not isinstance(entry[key], str) or not entry[key]):
            raise ValueError(f"{where}: {key} must be a non-empty string")


def _check_overlay(
    entry: Any, kind: str, allowed: frozenset[str], fields: dict, where: str
) -> None:
    """Check a map's contour or hatch.

    Raises
    ------
    ValueError
        If it has a key it cannot, names a field there is not, or its levels,
        conversion, title or settings are wrong.
    """
    if not isinstance(entry, dict) or not set(entry) <= allowed:
        raise ValueError(
            f"{where}: each of {kind} must have only {', '.join(sorted(allowed))}, "
            f"got {entry!r}"
        )
    if entry.get("field") not in fields:
        raise ValueError(
            f"{where}: {kind} names no field of fields, {entry.get('field')!r}"
        )
    values = _check_levels(entry.get("levels"), where)
    _check_convert(entry, where)
    _check_text(entry, ("title", "unit"), where)
    if ("title" in entry) != ("unit" in entry):
        raise ValueError(
            f"{where}: a {kind} with a title needs its unit, and one without none"
        )
    if kind == "hatches":
        if len(values) != 2:
            raise ValueError(
                f"{where}: a hatch needs two levels, got {entry['levels']!r}"
            )
        _check_text(entry, ("hatch",), where)
        if "hatch" not in entry:
            raise ValueError(f"{where}: a hatch needs its hatch")
    else:
        _check_text(entry, ("colors",), where)
        if (
            not _number(entry.get("linewidths", 1.0))
            or entry.get("linewidths", 1.0) <= 0
        ):
            raise ValueError(f"{where}: linewidths must be a positive number")
        if not isinstance(entry.get("labels", True), bool):
            raise ValueError(f"{where}: labels must be true or false")


def _check_map(name: str, spec: Any, fields: dict, winds: dict) -> None:
    """Check one map.

    Raises
    ------
    ValueError
        If any of its settings is wrong, or it has not one more color than
        levels.
    """
    where = f"Map {name}"
    if not isinstance(spec, dict) or not set(spec) <= _MAP_KEYS:
        raise ValueError(
            f"{where} must have only {', '.join(sorted(_MAP_KEYS))}, got {spec!r}"
        )
    if ("field" in spec) == ("vector" in spec):
        raise ValueError(f"{where} needs a field or a vector, and not both")
    if "field" in spec and spec["field"] not in fields:
        raise ValueError(f"{where} names no field of fields, {spec['field']!r}")
    if "vector" in spec and spec["vector"] not in winds:
        raise ValueError(f"{where}'s vector names no wind of winds, {spec['vector']!r}")
    if "minus" in spec and spec["minus"] not in fields:
        raise ValueError(f"{where}'s minus names no field of fields, {spec['minus']!r}")
    if "wind" in spec and spec["wind"] not in winds:
        raise ValueError(f"{where}'s wind names no wind of winds, {spec['wind']!r}")
    _check_convert(spec, where)
    for key in ("title", "unit"):
        if not isinstance(spec.get(key), str) or not spec[key]:
            raise ValueError(f"{where} needs a {key}")
    values = _check_levels(spec.get("levels"), where)
    if not _whole(spec.get("ticks")):
        raise ValueError(
            f"{where}'s ticks must be an integer, got {spec.get('ticks')!r}"
        )
    pieces = spec.get("colors")
    if not isinstance(pieces, list) or not pieces:
        raise ValueError(f"{where} needs colors")
    for piece in pieces:
        _check_color(piece, where)
    if _count(pieces) != len(values) + 1:
        raise ValueError(
            f"{where} has {_count(pieces)} colors, but its {len(values)} levels need "
            f"{len(values) + 1}: one below them, one between each two, one above"
        )
    for kind, allowed in (("contours", _CONTOUR_KEYS), ("hatches", _HATCH_KEYS)):
        overlays = spec.get(kind, [])
        if not isinstance(overlays, list):
            raise ValueError(f"{where}'s {kind} must be a list")
        for entry in overlays:
            _check_overlay(entry, kind, allowed, fields, where)


def load(path: Path = SPECS) -> dict[str, Any]:
    """Read and check the maps and their fields.

    Parameters
    ----------
    path : Path, optional
        The file, by default the agent's ``maps.yaml``

    Returns
    -------
    dict
        Its ``fields``, ``winds`` and ``maps``. Top-level keys starting with
        ``_``, which hold YAML anchors, are left out.

    Raises
    ------
    ValueError
        If anything in it is wrong. The message names where.
    """
    content = yaml.safe_load(path.read_text())
    if not isinstance(content, dict):
        raise ValueError(f"{path} must hold a mapping")
    content = {k: v for k, v in content.items() if not str(k).startswith("_")}
    if set(content) != {"fields", "winds", "maps"}:
        raise ValueError(
            f"{path} must have fields, winds and maps, got {sorted(content)}"
        )
    fields, winds, maps = content["fields"], content["winds"], content["maps"]
    for part in ("fields", "winds", "maps"):
        if not isinstance(content[part], dict) or not content[part]:
            raise ValueError(f"{path}'s {part} must be a non-empty mapping")
    for name, field in fields.items():
        if (
            not isinstance(field, dict)
            or set(field) != {"file", "keys"}
            or field["file"] not in FILES
            or not isinstance(field["keys"], dict)
            or not field["keys"]
            or not set(field["keys"]) <= set(KEYS)
            or not all(
                isinstance(value, KEYS[key]) and not isinstance(value, bool)
                for key, value in field["keys"].items()
            )
        ):
            raise ValueError(
                f"Field {name} must have a file, one of {', '.join(FILES)}, and keys, "
                f"of {', '.join(sorted(KEYS))}, got {field!r}"
            )
    for name, wind in winds.items():
        if (
            not isinstance(wind, dict)
            or set(wind) != {"u", "v"}
            or not {wind["u"], wind["v"]} <= set(fields)
        ):
            raise ValueError(f"Wind {name} must have a u and v of fields, got {wind!r}")
    for name, spec in maps.items():
        _check_map(str(name), spec, fields, winds)
    return {
        "fields": fields,
        "winds": {str(k): v for k, v in winds.items()},
        "maps": {str(k): v for k, v in maps.items()},
    }
