# SPDX-License-Identifier: Apache-2.0
"""Draw the maps of ``maps.yaml`` from one time of UPP's GRIB2 files.

The plot agent runs this on the ``compute`` resource with the Python of its
tasks, which needs the ``chiltepin[plots]`` extra: ecCodes reads the files, and
matplotlib and cartopy draw. Each map is drawn in the projection of the files'
grid, with pygraf's titles, colors and colorbar, and the Natural Earth
coastlines, borders and states the agent downloads. A map whose fields are not
all in the files, such as cloud cover in a forecast without the MYNN boundary
layer, is skipped, with why.

Usage::

    python -m chiltepin.agents.plots._draw --map-data DIR --output DIR
        --record FILE NAME=PATH [NAME=PATH ...]

``NAME`` is ``POSTTWO`` or ``POSTPRS``. The images are written to the output
directory as ``<map>_f<hour>.png``, with the forecast hour in three digits, as
pygraf names them. The record is a JSON file of the ``forecast_hour``, the
``images`` written, by map, and the maps ``skipped``, with why.
"""

import argparse
import datetime as dt
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from chiltepin.agents.mpas._plot_mesh import (
    BORDERS,
    COASTLINE,
    STATES,
    layer_complete,
    layer_path,
)
from chiltepin.agents.plots import _specs

# The model, in the title on the left
LABEL = "MPAS"
# pygraf's maps are 10 inches across their longer side, at 72 DPI
MAP_INCHES = 10.0
DPI = 72
# A map's height over its width, kept to these so the titles fit
MIN_RATIO = 0.25
MAX_RATIO = 4.0
# The room around the map, in inches
MARGIN = 0.3
TITLE_GAP = 0.75
TOP = 1.2
BAR_GAP = 0.15
BAR = 0.3
BOTTOM = 0.5
# pygraf's barbs: about this many along the shorter side of the grid
BARBS_ACROSS = 35
# UPP writes values it has none for as 9.9e10, and ecCodes gives the points a
# bitmap leaves out as the missing value. Both are masked.
MISSING = 1.0e30
UPP_SPVAL = 9.0e10
# The bit of GRIB2's resolution and component flags (its table 3.3) that says
# winds' u and v are along the grid's x and y, not east and north
UV_RELATIVE_TO_GRID = 0b1000
# Earth's radius of GRIB2's shapes of a spherical Earth, in m
EARTH_RADII = {0: 6367470.0, 6: 6371229.0}
# The map layers drawn, with their lines' widths, and the degrees around a
# grid they are cut to
LAYERS = ((COASTLINE, 0.5), (BORDERS, 0.5), (STATES, 0.3))
LAYER_MARGIN = 5.0
# The grids the maps can be drawn on, as ecCodes' gridType names them
_GRID_TYPES = ("lambert", "polar_stereographic", "mercator", "regular_ll")


class Missing(Exception):
    """A map's field is not in the files, so the map is skipped."""


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    """Read the command line.

    Parameters
    ----------
    argv : sequence of str
        The arguments, without the program's name

    Returns
    -------
    argparse.Namespace
        ``map_data``, ``output``, ``record``, ``specs`` and ``files``, the
        files by name
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--map-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--specs", type=Path, default=_specs.SPECS)
    parser.add_argument("files", nargs="+", metavar="NAME=PATH")
    args = parser.parse_args(argv)
    files = {}
    for entry in args.files:
        name, _, path = entry.partition("=")
        if name not in _specs.FILES or not path:
            parser.error(
                f"each file must be NAME=PATH, with NAME one of "
                f"{', '.join(_specs.FILES)}, got {entry!r}"
            )
        files[name] = Path(path)
    args.files = files
    return args


class Messages:
    """The messages of a GRIB2 file, found by their keys.

    Parameters
    ----------
    path : Path
        The file
    """

    def __init__(self, path: Path):
        import eccodes

        self.path = path
        self._index: list[tuple[dict[str, Any], int]] = []
        with open(path, "rb") as f:
            while (handle := eccodes.codes_grib_new_from_file(f)) is not None:
                try:
                    keys = {
                        key: eccodes.codes_get(handle, key, ktype=kind)
                        for key, kind in _specs.KEYS.items()
                    }
                    self._index.append(
                        (keys, eccodes.codes_get(handle, "offset", ktype=int))
                    )
                finally:
                    eccodes.codes_release(handle)

    def handle(self, keys: dict[str, Any], name: str) -> Any:
        """Return the handle of the one message with ``keys``.

        Parameters
        ----------
        keys : dict
            The message's keys
        name : str
            The field's name, for the message

        Returns
        -------
        Any
            The message's ecCodes handle, which the caller releases

        Raises
        ------
        Missing
            If no message, or more than one, has the keys.
        """
        import eccodes

        found = [
            offset
            for values, offset in self._index
            if all(values[key] == value for key, value in keys.items())
        ]
        if len(found) != 1:
            many = f"{len(found)} messages" if found else "no message"
            raise Missing(f"{self.path.name} has {many} of {name}")
        with open(self.path, "rb") as f:
            f.seek(found[0])
            return eccodes.codes_grib_new_from_file(f)


@dataclass
class Grid:
    """Where a grid's points are, and how to draw on it.

    Attributes
    ----------
    crs : cartopy.crs.Projection
        The map's projection
    data_crs : cartopy.crs.CRS
        The coordinates of ``x`` and ``y``
    x, y : numpy.ndarray
        Each point's coordinates, in ``data_crs``
    lon, lat : numpy.ndarray
        Each point's longitude and latitude
    extent : tuple
        The map's ``x0, x1, y0, y1``, in ``extent_crs``
    extent_crs : cartopy.crs.CRS
        The coordinates of ``extent``
    ratio : float
        The map's height over its width
    is_global : bool
        Whether the grid goes around the Earth, so its first column is added
        after its last
    grid_winds : bool
        Whether its winds' u and v are along ``x`` and ``y``
    shape : tuple
        The rows and columns of its values
    """

    crs: Any
    data_crs: Any
    x: np.ndarray
    y: np.ndarray
    lon: np.ndarray
    lat: np.ndarray
    extent: tuple[float, float, float, float]
    extent_crs: Any
    ratio: float
    is_global: bool
    grid_winds: bool
    shape: tuple[int, int]

    def wrap(self, values: np.ndarray) -> np.ndarray:
        """Return values with the first column added after the last, if global."""
        if not self.is_global:
            return values
        return np.ma.concatenate([values, values[:, :1]], axis=1)


def _globe(handle: Any) -> Any:
    """Return the spherical Earth of a message's grid.

    Raises
    ------
    ValueError
        If its Earth is not a sphere.
    """
    import cartopy.crs as ccrs
    import eccodes

    shape = eccodes.codes_get(handle, "shapeOfTheEarth")
    if shape in EARTH_RADII:
        radius = EARTH_RADII[shape]
    elif shape == 1:
        radius = eccodes.codes_get(
            handle, "scaledValueOfRadiusOfSphericalEarth"
        ) / 10 ** eccodes.codes_get(handle, "scaleFactorOfRadiusOfSphericalEarth")
    else:
        raise ValueError(f"The grid's Earth has shape {shape}, which is not a sphere")
    return ccrs.Globe(ellipse=None, semimajor_axis=radius, semiminor_axis=radius)


def grid_of(handle: Any) -> Grid:
    """Return the grid of a message.

    Parameters
    ----------
    handle : Any
        The message's ecCodes handle

    Returns
    -------
    Grid
        Its grid

    Raises
    ------
    ValueError
        If its grid is not Lambert conformal, polar stereographic, Mercator or
        latitude-longitude, or its Earth is not a sphere.
    """
    import cartopy.crs as ccrs
    import eccodes

    def get(key: str) -> Any:
        return eccodes.codes_get(handle, key)

    kind = get("gridType")
    if kind not in _GRID_TYPES:
        raise ValueError(
            f"The grid is {kind}, not one of {', '.join(_GRID_TYPES)}, which the "
            "maps are drawn on"
        )
    projected = kind != "regular_ll"
    columns, rows = get("Nx"), get("Ny")
    lat = eccodes.codes_get_array(handle, "latitudes").reshape(rows, columns)
    lon = eccodes.codes_get_array(handle, "longitudes").reshape(rows, columns)
    globe = _globe(handle)
    if not projected:
        # Increasing from the first column, across 0 or 180
        first = lon[0, 0]
        lon = (lon - first) % 360 + first
        span = get("iDirectionIncrementInDegrees") * columns
        is_global = span >= 359.99
        center = first + 180 if is_global else (lon.min() + lon.max()) / 2
        crs = ccrs.PlateCarree(central_longitude=float(center), globe=globe)
        data_crs = ccrs.PlateCarree(globe=globe)
        x, y = lon, lat
        if is_global:
            x = np.concatenate([lon, lon[:, :1] + 360], axis=1)
            y = np.concatenate([lat, lat[:, :1]], axis=1)
        extent = (lon.min(), lon.max(), lat.min(), lat.max())
        ratio = (extent[3] - extent[2]) / (extent[1] - extent[0])
        return Grid(
            crs,
            data_crs,
            x,
            y,
            lon,
            lat,
            extent,
            data_crs,
            ratio,
            is_global,
            True,
            (rows, columns),
        )
    if kind == "lambert":
        crs = ccrs.LambertConformal(
            central_longitude=get("LoVInDegrees"),
            central_latitude=get("LaDInDegrees"),
            standard_parallels=(get("Latin1InDegrees"), get("Latin2InDegrees")),
            globe=globe,
        )
    elif kind == "polar_stereographic":
        south = bool(get("projectionCentreFlag") & 128)
        crs = ccrs.Stereographic(
            central_latitude=-90 if south else 90,
            central_longitude=get("orientationOfTheGridInDegrees"),
            true_scale_latitude=get("LaDInDegrees"),
            globe=globe,
        )
    else:
        middle = lon[rows // 2, columns // 2]
        crs = ccrs.Mercator(
            central_longitude=float(middle),
            latitude_true_scale=get("LaDInDegrees"),
            globe=globe,
        )
    points = crs.transform_points(ccrs.Geodetic(globe=globe), lon, lat)
    x, y = points[..., 0], points[..., 1]
    extent = (x.min(), x.max(), y.min(), y.max())
    ratio = (extent[3] - extent[2]) / (extent[1] - extent[0])
    return Grid(
        crs,
        crs,
        x,
        y,
        lon,
        lat,
        extent,
        crs,
        ratio,
        False,
        bool(get("resolutionAndComponentFlags") & UV_RELATIVE_TO_GRID),
        (rows, columns),
    )


class Fields:
    """The fields of one time of UPP's files, read as the maps need them.

    Parameters
    ----------
    files : dict
        The files, by name
    specs : dict
        The maps and fields, as ``_specs.load()`` returns them
    """

    def __init__(self, files: dict[str, Path], specs: dict[str, Any]):
        self.specs = specs
        self.messages = {name: Messages(path) for name, path in files.items()}
        self.grid: Grid | None = None
        self.times: tuple[dt.datetime, dt.datetime] | None = None
        self._cache: dict[str, np.ma.MaskedArray] = {}

    def forget(self) -> None:
        """Forget the values read, so only one map's are kept at a time."""
        self._cache.clear()

    def values(self, name: str) -> np.ma.MaskedArray:
        """Return a field's values, with the points it has none for masked.

        The first field read sets the grid and times, which every other must
        share. Its values are kept until ``forget()``, for the overlays of the
        same map.

        Parameters
        ----------
        name : str
            The field, as ``fields`` names it

        Returns
        -------
        numpy.ma.MaskedArray
            Its values, in its own units, with the grid's shape

        Raises
        ------
        Missing
            If its file, or its message, is not there.
        ValueError
            If its grid is not the first field's.
        """
        import eccodes

        if name in self._cache:
            return self._cache[name]
        field = self.specs["fields"][name]
        if field["file"] not in self.messages:
            raise Missing(f"There is no {field['file']} file, which has {name}")
        handle = self.messages[field["file"]].handle(field["keys"], name)
        try:
            if self.grid is None:
                self.grid = grid_of(handle)
                self.times = _times(handle)
            eccodes.codes_set(handle, "missingValue", MISSING)
            raw = eccodes.codes_get_values(handle)
        finally:
            eccodes.codes_release(handle)
        if raw.size != self.grid.shape[0] * self.grid.shape[1]:
            raise ValueError(
                f"{name} has {raw.size} points, but the grid of the first field "
                f"has {self.grid.shape[0] * self.grid.shape[1]}"
            )
        values = np.ma.masked_greater_equal(raw.reshape(self.grid.shape), UPP_SPVAL)
        self._cache[name] = values
        return values

    def shaded(self, spec: dict[str, Any]) -> np.ma.MaskedArray:
        """Return the values a map shades, in its units.

        Parameters
        ----------
        spec : dict
            The map

        Returns
        -------
        numpy.ma.MaskedArray
            Its field, or its wind's speed, less its ``minus``, converted
        """
        if "vector" in spec:
            wind = self.specs["winds"][spec["vector"]]
            values = np.ma.hypot(self.values(wind["u"]), self.values(wind["v"]))
        else:
            values = self.values(spec["field"])
        if "minus" in spec:
            values = values - self.values(spec["minus"])
        return convert(values, spec)


def convert(values: np.ma.MaskedArray, entry: dict[str, Any]) -> np.ma.MaskedArray:
    """Return values in the units of a map or overlay, by its ``convert``."""
    if "convert" not in entry:
        return values
    return _specs.CONVERSIONS[entry["convert"]](values)


def _times(handle: Any) -> tuple[dt.datetime, dt.datetime]:
    """Return a message's forecast start and valid time."""
    import eccodes

    def at(date: str, time: str) -> dt.datetime:
        stamp = (
            f"{eccodes.codes_get(handle, date)}{eccodes.codes_get(handle, time):04d}"
        )
        return dt.datetime.strptime(stamp, "%Y%m%d%H%M")

    return at("dataDate", "dataTime"), at("validityDate", "validityTime")


def map_layers(map_data: Path, grid: Grid) -> list[tuple[Any, float]]:
    """Return the map layers' features on a grid, and their lines' widths.

    Each layer is read once for every map of a time, cut to the grid's
    longitudes and latitudes, and some degrees around them, unless the grid
    spans more than half the Earth's longitudes, and projected to the map's
    projection once, so each map does not project the whole layer again.

    Parameters
    ----------
    map_data : Path
        The directory the agent downloads the Natural Earth layers to
    grid : Grid
        The grid the maps are drawn on

    Returns
    -------
    list
        Each layer's cartopy feature, in the map's projection, and its width

    Raises
    ------
    FileNotFoundError
        If a layer is not there.
    """
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import shapely
    from cartopy.io import shapereader

    lon = (grid.lon + 180) % 360 - 180
    area = None
    if not grid.is_global and lon.max() - lon.min() < 180:
        area = shapely.box(
            lon.min() - LAYER_MARGIN,
            max(grid.lat.min() - LAYER_MARGIN, -90),
            lon.max() + LAYER_MARGIN,
            min(grid.lat.max() + LAYER_MARGIN, 90),
        )
    features = []
    for layer, width in LAYERS:
        path = layer_path(map_data, layer)
        if not layer_complete(path):
            raise FileNotFoundError(f"The map layer {path} is missing")
        projected = []
        for geometry in shapereader.Reader(str(path)).geometries():
            if area is not None:
                geometry = geometry.intersection(area)
            if not geometry.is_empty:
                projected.append(
                    grid.crs.project_geometry(geometry, ccrs.PlateCarree())
                )
        features.append(
            (
                cfeature.ShapelyFeature(
                    projected, grid.crs, facecolor="none", edgecolor="k"
                ),
                width,
            )
        )
    return features


def _layout(ratio: float) -> tuple[float, float, float, float]:
    """Return a map's width and height, and the figure's, in inches.

    Parameters
    ----------
    ratio : float
        The map's height over its width, kept from ``MIN_RATIO`` to
        ``MAX_RATIO``

    Returns
    -------
    tuple
        The map's width and height, and the figure's
    """
    ratio = min(max(ratio, MIN_RATIO), MAX_RATIO)
    width, height = (
        (MAP_INCHES, MAP_INCHES * ratio)
        if ratio <= 1
        else (MAP_INCHES / ratio, MAP_INCHES)
    )
    return (
        width,
        height,
        width + 2 * MARGIN,
        height + TOP + BAR_GAP + BAR + BOTTOM,
    )


def right_title(spec: dict[str, Any]) -> str:
    """Return the title on a map's right, of what is drawn over its shading.

    As pygraf's: the titled hatches, then the titled contours, with their
    units, and the wind barbs.
    """
    lines = [
        f"{entry['title']} ({entry['unit']}, hatched)"
        for entry in spec.get("hatches", [])
        if "title" in entry
    ]
    contoured = [entry for entry in spec.get("contours", []) if "title" in entry]
    if contoured:
        titles = ", ".join(entry["title"] for entry in contoured)
        units = ", ".join(entry["unit"] for entry in contoured)
        lines.append(f"{titles} ({units}, contoured)")
    if "wind" in spec:
        lines.append(f"{spec['wind']} Wind (kt)")
    return "\n".join(lines)


def draw(
    spec: dict[str, Any],
    fields: Fields,
    layers: list[tuple[Any, float]],
    output: Path,
) -> None:
    """Draw one map, as pygraf would, to a PNG image.

    Parameters
    ----------
    spec : dict
        The map
    fields : Fields
        The time's fields
    layers : list
        The map layers, as ``map_layers()`` returns them
    output : Path
        The image

    Raises
    ------
    Missing
        If one of its fields is not in the files.
    """
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt

    # Every field it needs, read first, so a missing one draws nothing
    shaded = fields.shaded(spec)
    overlays = {
        kind: [
            (entry, convert(fields.values(entry["field"]), entry))
            for entry in spec.get(kind, [])
        ]
        for kind in ("contours", "hatches")
    }
    wind = None
    if "wind" in spec:
        names = fields.specs["winds"][spec["wind"]]
        wind = tuple(
            _specs.CONVERSIONS["ms_to_kt"](fields.values(names[c])) for c in ("u", "v")
        )
    grid = fields.grid
    start, valid = fields.times
    width, height, fig_width, fig_height = _layout(grid.ratio)
    fig = plt.figure(figsize=(fig_width, fig_height))
    try:
        left = MARGIN / fig_width
        bottom = (BOTTOM + BAR + BAR_GAP) / fig_height
        ax = fig.add_axes(
            [left, bottom, width / fig_width, height / fig_height], projection=grid.crs
        )
        if grid.is_global:
            ax.set_global()
        else:
            ax.set_extent(grid.extent, crs=grid.extent_crs)
        values = _specs.levels(spec["levels"])
        filled = ax.contourf(
            grid.x,
            grid.y,
            grid.wrap(shaded),
            levels=values,
            colors=_specs.colors(spec["colors"]),
            extend="both",
            transform=grid.data_crs,
        )
        for feature, line in layers:
            ax.add_feature(feature, linewidth=line)
        for entry, data in overlays["contours"]:
            contour_levels = _specs.levels(entry["levels"])
            lines = ax.contour(
                grid.x,
                grid.y,
                grid.wrap(data),
                levels=contour_levels,
                colors=entry.get("colors", "k"),
                linewidths=entry.get("linewidths", 1.0),
                transform=grid.data_crs,
            )
            labeled = [level for level in contour_levels[::4] if level in lines.levels]
            if entry.get("labels", True) and labeled:
                ax.clabel(
                    lines, labeled, colors="k", fmt="%1.0f", fontsize=10, inline=True
                )
        for entry, data in overlays["hatches"]:
            ax.contourf(
                grid.x,
                grid.y,
                grid.wrap(data),
                levels=_specs.levels(entry["levels"]),
                colors="none",
                hatches=[entry["hatch"]],
                transform=grid.data_crs,
            )
        if wind is not None:
            rows, columns = grid.shape
            stride = max(1, round(min(rows, columns) / BARBS_ACROSS))
            pick = (slice(None, None, stride), slice(None, None, stride))
            x, y, transform = (
                (grid.x, grid.y, grid.data_crs)
                if grid.grid_winds
                else (grid.lon, grid.lat, ccrs.PlateCarree())
            )
            if grid.is_global:
                x, y = x[:, :-1], y[:, :-1]
            ax.barbs(
                x[pick],
                y[pick],
                wind[0][pick],
                wind[1][pick],
                barbcolor="k",
                flagcolor="k",
                length=5,
                linewidth=0.2,
                sizes={"spacing": 0.25},
                transform=transform,
            )
        cax = fig.add_axes(
            [left, BOTTOM / fig_height, width / fig_width, BAR / fig_height]
        )
        bar = fig.colorbar(
            filled,
            cax=cax,
            orientation="horizontal",
            ticks=_specs.ticks(values, spec["ticks"]),
        )
        bar.ax.tick_params(labelsize=12)
        stamp = "%Y%m%d %H UTC"
        hour = int((valid - start).total_seconds() // 3600)
        ax.set_title(
            f"{LABEL}: {start:{stamp}}\nFcst Hr: {hour}, Valid Time {valid:{stamp}}",
            loc="left",
            fontsize=14,
        )
        ax.set_title(right_title(spec), loc="right", fontsize=14)
        fig.text(
            left + width / fig_width / 2,
            (BOTTOM + BAR + BAR_GAP + height + TITLE_GAP) / fig_height,
            f"{spec['title']} ({spec['unit']}, shaded)",
            ha="center",
            va="bottom",
            fontsize=18,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        partial = output.with_name(f".{output.name}.partial")
        fig.savefig(partial, format="png", dpi=DPI, bbox_inches="tight")
        partial.replace(output)
    finally:
        plt.close(fig)


def draw_all(
    files: dict[str, Path], map_data: Path, output: Path, specs: dict[str, Any]
) -> dict[str, Any]:
    """Draw every map of one time.

    Parameters
    ----------
    files : dict
        UPP's files of the time, by name
    map_data : Path
        The directory of the Natural Earth layers
    output : Path
        The directory the images are written to
    specs : dict
        The maps, as ``_specs.load()`` returns them

    Returns
    -------
    dict
        The ``forecast_hour``, the ``images`` written, by map, and the maps
        ``skipped``, with why
    """
    import matplotlib

    matplotlib.use("Agg")
    fields = Fields(files, specs)
    images: dict[str, str] = {}
    skipped: dict[str, str] = {}
    drawn: dict[str, dict[str, Any]] = {}
    for name, spec in specs["maps"].items():
        try:
            # The time's hour is known once a field is read
            fields.shaded(spec)
        except Missing as e:
            skipped[name] = str(e)
            continue
        finally:
            fields.forget()
        drawn[name] = spec
    if fields.times is None:
        return {"forecast_hour": None, "images": images, "skipped": skipped}
    layers = map_layers(map_data, fields.grid)
    start, valid = fields.times
    hour = int((valid - start).total_seconds() // 3600)
    for name, spec in drawn.items():
        path = output / f"{name}_f{hour:03d}.png"
        try:
            draw(spec, fields, layers, path)
        except Missing as e:
            skipped[name] = str(e)
            continue
        finally:
            fields.forget()
        images[name] = str(path)
    return {"forecast_hour": hour, "images": images, "skipped": skipped}


def main(argv: Sequence[str] | None = None) -> int:
    """Draw the maps of one time, and write the record.

    Parameters
    ----------
    argv : sequence of str, optional
        The arguments, by default the command line's

    Returns
    -------
    int
        0, once the record is written
    """
    args = parse_args(sys.argv[1:] if argv is None else argv)
    specs = _specs.load(args.specs)
    record = draw_all(args.files, args.map_data, args.output, specs)
    args.record.parent.mkdir(parents=True, exist_ok=True)
    partial = args.record.with_name(f".{args.record.name}.partial")
    partial.write_text(json.dumps(record, indent=2) + "\n")
    partial.replace(args.record)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
