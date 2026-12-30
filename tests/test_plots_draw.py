# SPDX-License-Identifier: Apache-2.0
"""Tests of the plot agent's drawing, on GRIB2 files the tests write.

The test extra installs the plotting packages, so these tests write small UPP
files with ecCodes, on each grid MPASSIT can write, and draw their maps
in-process, over small stand-ins for the Natural Earth layers. The integration
test draws the maps of a real forecast, in the agent's own environment.
"""

import json
import subprocess
from pathlib import Path

import cartopy.crs as ccrs
import eccodes
import numpy as np
import pytest
import shapefile
import yaml
from PIL import Image

from chiltepin.agents.mpas import _plot_mesh
from chiltepin.agents.plots import _draw, _specs
from chiltepin.agents.plots.plots import _PlotBehavior

SPECS = _specs.load()
# Values of each field, in its own units, from the first to the last point:
# (low, high)
RANGES = {
    "tmp_2m": (285, 305),
    "dpt_2m": (260, 290),
    "rh_2m": (10, 100),
    "ugrd_10m": (-10, 15),
    "vgrd_10m": (5, -8),
    "gust": (0, 30),
    "mslma": (100000, 102000),
    "pres_sfc": (70000, 101000),
    "hgt_sfc": (3000, 0),
    "apcp": (0, 30),
    "pwat": (5, 40),
    "hpbl": (100, 3000),
    "vis": (100, 30000),
    "snod": (0, 0.5),
    "weasd": (0, 50),
    "lhtfl": (-50, 400),
    "shtfl": (-50, 300),
    "refc": (0, 60),
    "refd_1km": (0, 50),
    "cape_sfc": (0, 3000),
    "cape_mu": (0, 4000),
    "cin_sfc": (-200, 0),
    "hlcy_01": (0, 300),
    "hlcy_03": (0, 500),
    "mxuphl_25": (0, 200),
    "hgt_ceiling": (3500, 12000),
    "tcdc": (0, 100),
    "lcdc": (0, 100),
    "mcdc": (0, 100),
    "hcdc": (0, 100),
    "absv_500mb": (0, 3e-4),
    "vvel_700mb": (-2, 2),
    "rh_850mb": (10, 100),
}
HEIGHTS = {250: (10300, 10600), 500: (5600, 5900), 700: (3000, 3200), 850: (1400, 1600)}
TEMPERATURES = {500: (250, 265), 700: (265, 280), 850: (280, 295)}


def values_of(name, rows, columns):
    """Values that change across the grid, for a field."""
    if name in RANGES:
        low, high = RANGES[name]
    else:
        kind, _, level = name.partition("_")
        pressure = int(level.removesuffix("mb"))
        low, high = {
            "hgt": HEIGHTS,
            "tmp": TEMPERATURES,
            "ugrd": {pressure: (10, 40)},
            "vgrd": {pressure: (-5, 20)},
        }[kind][pressure]
    ramp = np.linspace(0, 1, rows * columns).reshape(rows, columns)
    return low + (high - low) * ramp


def set_keys(handle, keys, hour, start):
    """Set a message's field, level and time from a field's keys."""

    def put(key, value):
        eccodes.codes_set(handle, key, value)

    put("dataDate", start[0])
    put("dataTime", start[1])
    statistical = keys.get("stepType", "instant") != "instant"
    if statistical:
        put("productDefinitionTemplateNumber", 8)
    for key in ("discipline", "parameterCategory", "parameterNumber"):
        put(key, keys[key])
    first = keys["typeOfFirstFixedSurface"]
    put("typeOfFirstFixedSurface", first)
    if "topLevel" in keys:
        put("typeOfSecondFixedSurface", first)
        put("scaleFactorOfFirstFixedSurface", 0)
        put("scaledValueOfFirstFixedSurface", keys["topLevel"])
        put("scaleFactorOfSecondFixedSurface", 0)
        put("scaledValueOfSecondFixedSurface", keys["bottomLevel"])
    elif "level" in keys:
        put("level", keys["level"])
    if statistical:
        put("stepType", keys["stepType"])
        put("startStep", keys.get("startStep", max(hour - 1, 0)))
        put("endStep", hour)
    else:
        put("forecastTime", hour)


def lambert(handle, earth_relative=False):
    for key, value in {
        "gridDefinitionTemplateNumber": 30,
        "shapeOfTheEarth": 6,
        "Nx": 19,
        "Ny": 15,
        "latitudeOfFirstGridPointInDegrees": 36.76,
        "longitudeOfFirstGridPointInDegrees": 250.0,
        "LaDInDegrees": 40.0,
        "LoVInDegrees": 255.0,
        "Latin1InDegrees": 40.0,
        "Latin2InDegrees": 40.0,
        "DxInMetres": 50000,
        "DyInMetres": 50000,
        "scanningMode": 64,
    }.items():
        eccodes.codes_set(handle, key, value)
    return 15, 19


def polar(handle, south=False):
    for key, value in {
        "gridDefinitionTemplateNumber": 20,
        "shapeOfTheEarth": 1,
        "scaleFactorOfRadiusOfSphericalEarth": 1,
        "scaledValueOfRadiusOfSphericalEarth": 63712290,
        "Nx": 12,
        "Ny": 10,
        "latitudeOfFirstGridPointInDegrees": -60.0 if south else 50.0,
        "longitudeOfFirstGridPointInDegrees": 250.0,
        "LaDInDegrees": -60.0 if south else 60.0,
        "orientationOfTheGridInDegrees": 255.0,
        "projectionCentreFlag": 128 if south else 0,
        "DxInMetres": 60000,
        "DyInMetres": 60000,
        "scanningMode": 64,
    }.items():
        eccodes.codes_set(handle, key, value)
    return 10, 12


def mercator(handle):
    for key, value in {
        "gridDefinitionTemplateNumber": 10,
        "shapeOfTheEarth": 0,
        "Ni": 12,
        "Nj": 10,
        "latitudeOfFirstGridPointInDegrees": 20.0,
        "longitudeOfFirstGridPointInDegrees": 270.0,
        "latitudeOfLastGridPointInDegrees": 25.0,
        "longitudeOfLastGridPointInDegrees": 276.0,
        "LaDInDegrees": 20.0,
        "DiInMetres": 55000,
        "DjInMetres": 55000,
        "scanningMode": 64,
    }.items():
        eccodes.codes_set(handle, key, value)
    return 10, 12


def lat_lon(handle, whole=True):
    columns = 36 if whole else 8
    for key, value in {
        "shapeOfTheEarth": 6,
        "Ni": columns,
        "Nj": 19 if whole else 6,
        "latitudeOfFirstGridPointInDegrees": 90.0 if whole else 50.0,
        "longitudeOfFirstGridPointInDegrees": 0.0 if whole else 350.0,
        "latitudeOfLastGridPointInDegrees": -90.0 if whole else 45.0,
        "longitudeOfLastGridPointInDegrees": 350.0 if whole else 7.5,
        "iDirectionIncrementInDegrees": 10.0 if whole else 2.5,
        "jDirectionIncrementInDegrees": 10.0 if whole else 1.0,
    }.items():
        eccodes.codes_set(handle, key, value)
    return (19, 36) if whole else (6, columns)


def regional_lat_lon(handle):
    return lat_lon(handle, whole=False)


def south_polar(handle):
    return polar(handle, south=True)


def message(
    keys, grid, name=None, hour=6, start=(20240601, 1200), values=None, flags=0b111000
):
    """Return a message of a field on a grid, with values that change across it."""
    handle = eccodes.codes_grib_new_from_samples("GRIB2")
    rows, columns = grid(handle)
    set_keys(handle, keys, hour, start)
    eccodes.codes_set(handle, "resolutionAndComponentFlags", flags)
    if values is None:
        values = values_of(name, rows, columns)
    eccodes.codes_set_values(handle, np.asarray(values, dtype=float).ravel())
    return handle


def write_upp(directory, grid, leave_out=(), hour=6, flags=0b111000, specs=SPECS):
    """Write the POSTTWO and POSTPRS files of a time, with every field of specs."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = {name: directory / f"{name}.GrbF{hour:02d}" for name in _specs.FILES}
    files = {name: open(path, "wb") for name, path in paths.items()}
    try:
        for name, field in specs["fields"].items():
            if name in leave_out:
                continue
            handle = message(field["keys"], grid, name, hour=hour, flags=flags)
            eccodes.codes_write(handle, files[field["file"]])
            eccodes.codes_release(handle)
    finally:
        for f in files.values():
            f.close()
    return paths


@pytest.fixture(scope="module")
def map_data(tmp_path_factory):
    """Write small stand-ins for the three Natural Earth layers the maps draw."""
    directory = tmp_path_factory.mktemp("plots-map")
    lines = {
        _plot_mesh.COASTLINE: [[[-125, 40], [-80, 40]], [[170, -70], [175, -60]]],
        _plot_mesh.BORDERS: [[[-110, 32], [-100, 32]]],
        _plot_mesh.STATES: [
            [[-109, 37], [-102, 37], [-102, 41], [-109, 41], [-109, 37]]
        ],
    }
    for layer, parts in lines.items():
        path = _plot_mesh.layer_path(directory, layer)
        path.parent.mkdir(parents=True, exist_ok=True)
        with shapefile.Writer(str(path), shapeType=shapefile.POLYLINE) as writer:
            writer.field("name", "C")
            for part in parts:
                writer.line([part])
                writer.record("line")
    return directory


def colored(path):
    """Whether an image has more than a few colors, so it shows a map."""
    image = Image.open(path).convert("RGB")
    return len(image.getcolors(maxcolors=1 << 20)) > 20


# The command line


def test_parse_args(tmp_path):
    args = _draw.parse_args(
        ["--map-data", "/m", "--output", "/o", "--record", "/r.json"]
        + ["POSTTWO=/a/POSTTWO.GrbF06", "POSTPRS=/a/POSTPRS.GrbF06"]
    )
    assert (args.map_data, args.output, args.record) == (
        Path("/m"),
        Path("/o"),
        Path("/r.json"),
    )
    assert args.specs == _specs.SPECS
    assert args.files == {
        "POSTTWO": Path("/a/POSTTWO.GrbF06"),
        "POSTPRS": Path("/a/POSTPRS.GrbF06"),
    }


@pytest.mark.parametrize("entry", ["POSTNAT=/a", "POSTTWO=", "POSTTWO"])
def test_parse_args_refuses_wrong_files(entry, capsys):
    with pytest.raises(SystemExit):
        _draw.parse_args(
            ["--map-data", "/m", "--output", "/o", "--record", "/r", entry]
        )
    assert "each file must be NAME=PATH" in capsys.readouterr().err


# Messages, grids and fields


def test_messages_are_found_by_their_keys(tmp_path):
    paths = write_upp(tmp_path, lambert)
    messages = _draw.Messages(paths["POSTTWO"])
    handle = messages.handle(SPECS["fields"]["tmp_2m"]["keys"], "tmp_2m")
    try:
        assert eccodes.codes_get(handle, "shortName") == "2t"
    finally:
        eccodes.codes_release(handle)
    with pytest.raises(_draw.Missing, match="POSTTWO.GrbF06 has no message of x"):
        messages.handle({"discipline": 9}, "x")
    # Any height: the surface's and the ceiling's
    keys = {"discipline": 0, "parameterCategory": 3, "parameterNumber": 5}
    with pytest.raises(_draw.Missing, match="has 2 messages of height"):
        messages.handle(keys, "height")


def grid_of(grid, flags=0b111000):
    handle = message(SPECS["fields"]["tmp_2m"]["keys"], grid, "tmp_2m", flags=flags)
    try:
        return _draw.grid_of(handle)
    finally:
        eccodes.codes_release(handle)


def test_a_lambert_grid():
    grid = grid_of(lambert)
    assert isinstance(grid.crs, ccrs.LambertConformal)
    assert grid.data_crs is grid.crs and grid.extent_crs is grid.crs
    assert grid.shape == (15, 19) and grid.x.shape == (15, 19)
    assert grid.lat[0, 0] == pytest.approx(36.76)
    assert grid.lon[0, 0] == pytest.approx(250.0)
    # Points 50 km apart along x
    assert np.diff(grid.x[0]) == pytest.approx(50000, rel=1e-3)
    assert grid.ratio == pytest.approx(14 / 18, rel=1e-3)
    assert not grid.is_global
    assert grid.grid_winds
    assert grid.crs.globe.semimajor_axis == 6371229.0


def test_winds_relative_to_the_earth_are_known():
    assert not grid_of(lambert, flags=0b110000).grid_winds


@pytest.mark.parametrize(
    ("grid", "pole"),
    [(polar, 90), (south_polar, -90)],
)
def test_a_polar_stereographic_grid(grid, pole):
    made = grid_of(grid)
    assert isinstance(made.crs, ccrs.Stereographic)
    assert made.crs.proj4_params["lat_0"] == pole
    assert made.crs.globe.semimajor_axis == pytest.approx(6371229.0)
    assert made.shape == (10, 12)


def test_a_mercator_grid():
    grid = grid_of(mercator)
    assert isinstance(grid.crs, ccrs.Mercator)
    assert grid.crs.globe.semimajor_axis == 6367470.0
    assert grid.shape == (10, 12)


def test_a_global_lat_lon_grid():
    grid = grid_of(lat_lon)
    assert isinstance(grid.crs, ccrs.PlateCarree)
    assert grid.is_global
    assert grid.grid_winds
    assert grid.shape == (19, 36)
    # The first column again after the last, so the map closes
    assert grid.x.shape == (19, 37)
    assert grid.x[0, -1] == 360
    assert grid.wrap(np.ma.arange(36.0).reshape(1, 36)).shape == (1, 37)
    assert grid.crs.proj4_params["pm"] == 180


def test_a_regional_lat_lon_grid_across_the_prime_meridian():
    grid = grid_of(regional_lat_lon)
    assert not grid.is_global
    # Longitudes increase across 0
    assert list(grid.lon[0]) == pytest.approx([-10 + 2.5 * i for i in range(8)])
    assert grid.extent == pytest.approx((-10, 7.5, 45, 50))
    assert grid.crs.proj4_params["pm"] == pytest.approx(-1.25)
    values = np.ma.ones((6, 8))
    assert grid.wrap(values) is values


def test_other_grids_are_refused():
    handle = eccodes.codes_grib_new_from_samples("GRIB2")
    eccodes.codes_set(handle, "gridDefinitionTemplateNumber", 40)
    try:
        with pytest.raises(ValueError, match="The grid is regular_gg"):
            _draw.grid_of(handle)
    finally:
        eccodes.codes_release(handle)


def test_an_earth_that_is_not_a_sphere_is_refused():
    handle = eccodes.codes_grib_new_from_samples("GRIB2")
    eccodes.codes_set(handle, "shapeOfTheEarth", 4)
    try:
        with pytest.raises(ValueError, match="has shape 4, which is not a sphere"):
            _draw.grid_of(handle)
    finally:
        eccodes.codes_release(handle)


def test_fields_are_read_once_with_missing_points_masked(tmp_path):
    keys = SPECS["fields"]["tmp_2m"]["keys"]
    values = np.full((15, 19), 290.0)
    values[0, 0] = 9.9e10
    path = tmp_path / "POSTTWO.GrbF06"
    with open(path, "wb") as f:
        handle = message(keys, lambert, values=values)
        eccodes.codes_write(handle, f)
        eccodes.codes_release(handle)
        # A bitmap's missing point
        handle = message(SPECS["fields"]["dpt_2m"]["keys"], lambert, values=values)
        eccodes.codes_set(handle, "bitmapPresent", 1)
        eccodes.codes_set(handle, "missingValue", 9999)
        bitmapped = np.full((15, 19), 280.0)
        bitmapped[1, 1] = 9999
        eccodes.codes_set_values(handle, bitmapped.ravel())
        eccodes.codes_write(handle, f)
        eccodes.codes_release(handle)
    fields = _draw.Fields({"POSTTWO": path}, SPECS)
    read = fields.values("tmp_2m")
    assert read.mask[0, 0] and read.count() == 15 * 19 - 1
    assert fields.values("tmp_2m") is read
    dew = fields.values("dpt_2m")
    assert dew.mask[1, 1] and dew.count() == 15 * 19 - 1
    assert fields.times[1].hour == 18
    with pytest.raises(
        _draw.Missing, match="There is no POSTPRS file, which has tmp_500mb"
    ):
        fields.values("tmp_500mb")


def test_fields_must_share_the_first_one_s_grid(tmp_path):
    path = tmp_path / "POSTTWO.GrbF06"
    with open(path, "wb") as f:
        for name, grid in (("tmp_2m", lambert), ("dpt_2m", polar)):
            handle = message(SPECS["fields"][name]["keys"], grid, name)
            eccodes.codes_write(handle, f)
            eccodes.codes_release(handle)
    fields = _draw.Fields({"POSTTWO": path}, SPECS)
    fields.values("tmp_2m")
    with pytest.raises(ValueError, match="dpt_2m has 120 points, but the grid"):
        fields.values("dpt_2m")


def test_shaded_values_in_the_map_s_units(tmp_path):
    fields = _draw.Fields(write_upp(tmp_path, lambert), SPECS)
    temp = fields.shaded(SPECS["maps"]["temp_2m"])
    assert temp[0, 0] == pytest.approx((285 - 273.15) * 9 / 5 + 32)
    speed = fields.shaded(SPECS["maps"]["wspeed_10m"])
    assert speed[0, 0] == pytest.approx(np.hypot(-10, 5) * 1.9438)
    # The ceiling, above the ground, in kft
    ceiling = fields.shaded(SPECS["maps"]["ceil_ua"])
    assert ceiling[0, 0] == pytest.approx(500 / 304.8)
    rh = fields.shaded(SPECS["maps"]["rh_2m"])
    assert rh[0, 0] == pytest.approx(10)
    # Values are kept until forgotten
    assert fields.values("rh_2m") is fields.values("rh_2m")
    kept = fields.values("rh_2m")
    fields.forget()
    assert fields.values("rh_2m") is not kept


# Titles and layout


def test_the_right_title_names_the_overlays():
    specs = SPECS["maps"]
    assert _draw.right_title(specs["rh_2m"]) == ""
    assert _draw.right_title(specs["temp_2m"]) == "10m Wind (kt)"
    assert _draw.right_title(specs["temp_500mb"]) == (
        "Geop. Height (dm, contoured)\n500mb Wind (kt)"
    )
    assert _draw.right_title(specs["cape_sfc"]) == "Surface CIN < -50 (J/kg, hatched)"
    two = {
        "contours": [
            {"title": "A", "unit": "m"},
            {"title": "B", "unit": "K"},
            {"field": "x"},
        ]
    }
    assert _draw.right_title(two) == "A, B (m, K, contoured)"


@pytest.mark.parametrize(
    ("ratio", "size"),
    [(0.5, (10, 5)), (1, (10, 10)), (2, (5, 10)), (0.01, (10, 2.5)), (100, (2.5, 10))],
)
def test_the_map_keeps_its_shape_within_10_inches(ratio, size):
    width, height, fig_width, fig_height = _draw._layout(ratio)
    assert (width, height) == pytest.approx(size)
    assert fig_width == pytest.approx(width + 2 * _draw.MARGIN)
    assert fig_height > height


# Drawing


def test_every_map_is_drawn_on_a_lambert_grid(tmp_path, map_data):
    paths = write_upp(tmp_path / "upp", lambert)
    output = tmp_path / "maps"
    made = _draw.draw_all(paths, map_data, output, SPECS)
    assert made["forecast_hour"] == 6
    assert made["skipped"] == {}
    assert set(made["images"]) == set(SPECS["maps"])
    for name, path in made["images"].items():
        assert path == str(output / f"{name}_f006.png")
        assert colored(path), name
    # Only the images, and no partial files
    assert {p.name for p in output.iterdir()} == {
        f"{name}_f006.png" for name in SPECS["maps"]
    }


def test_maps_without_their_fields_are_skipped(tmp_path, map_data):
    # As UPP writes for WSM6: no cloud cover
    leave_out = ("tcdc", "lcdc", "mcdc", "hcdc", "ugrd_850mb", "pres_sfc")
    paths = write_upp(tmp_path / "upp", lambert, leave_out=leave_out, hour=0)
    specs = {
        **SPECS,
        "maps": {
            name: SPECS["maps"][name]
            for name in (
                "temp_2m",
                "cloudcover_total",
                "cloudcover_low",
                "temp_850mb",
                "rh_850mb",
            )
        },
    }
    made = _draw.draw_all(paths, map_data, tmp_path / "maps", specs)
    assert made["forecast_hour"] == 0
    assert set(made["images"]) == {"temp_2m"}
    assert made["images"]["temp_2m"].endswith("temp_2m_f000.png")
    assert made["skipped"] == {
        "cloudcover_total": "POSTTWO.GrbF00 has no message of tcdc",
        "cloudcover_low": "POSTTWO.GrbF00 has no message of lcdc",
        # Its shading is there, but not its overlays, so it is skipped as it is
        # drawn
        "temp_850mb": "POSTTWO.GrbF00 has no message of pres_sfc",
        "rh_850mb": "POSTTWO.GrbF00 has no message of pres_sfc",
    }


def test_no_maps_are_drawn_without_their_fields(tmp_path, map_data):
    paths = write_upp(tmp_path / "upp", lambert, leave_out=tuple(SPECS["fields"]))
    made = _draw.draw_all(paths, map_data, tmp_path / "maps", SPECS)
    assert made["forecast_hour"] is None
    assert made["images"] == {}
    assert set(made["skipped"]) == set(SPECS["maps"])


SOME = ("temp_2m", "temp_500mb", "cape_sfc", "pres_msl")


@pytest.mark.parametrize(
    ("grid", "flags"),
    [
        (polar, 0b111000),
        (polar, 0b110000),
        (south_polar, 0b111000),
        (mercator, 0b110000),
        (lat_lon, 0b110000),
        (regional_lat_lon, 0b110000),
    ],
)
def test_maps_are_drawn_on_each_grid(tmp_path, map_data, grid, flags):
    specs = {**SPECS, "maps": {name: SPECS["maps"][name] for name in SOME}}
    paths = write_upp(tmp_path / "upp", grid, flags=flags)
    made = _draw.draw_all(paths, map_data, tmp_path / "maps", specs)
    assert made["skipped"] == {}
    assert all(colored(path) for path in made["images"].values())


def test_a_missing_map_layer_fails(tmp_path, map_data):
    paths = write_upp(tmp_path / "upp", lambert)
    with pytest.raises(FileNotFoundError, match="ne_10m_coastline.shp is missing"):
        _draw.draw_all(paths, tmp_path / "nothing", tmp_path / "maps", SPECS)


def test_map_layers_are_cut_to_the_grid(tmp_path, map_data):
    grid = grid_of(lambert)
    near = _draw.map_layers(map_data, grid)
    # The coastline's line near Antarctica is left out
    assert len(list(near[0][0].geometries())) == 1
    assert [width for _, width in near] == [0.5, 0.5, 0.3]
    whole = _draw.map_layers(map_data, grid_of(lat_lon))
    assert len(list(whole[0][0].geometries())) == 2


def test_main_draws_and_writes_its_record(tmp_path, map_data):
    specs = {**SPECS, "maps": {"temp_2m": SPECS["maps"]["temp_2m"]}}
    raw = yaml.safe_load(_specs.SPECS.read_text())
    raw["maps"] = {"temp_2m": raw["maps"]["temp_2m"]}
    spec_path = tmp_path / "maps.yaml"
    spec_path.write_text(yaml.safe_dump(raw))
    paths = write_upp(tmp_path / "upp", lambert, specs=specs)
    record = tmp_path / "out" / "record.json"
    code = _draw.main(
        ["--map-data", str(map_data), "--output", str(tmp_path / "maps")]
        + ["--record", str(record), "--specs", str(spec_path)]
        + [f"{name}={path}" for name, path in paths.items()]
    )
    assert code == 0
    assert json.loads(record.read_text()) == {
        "forecast_hour": 6,
        "images": {"temp_2m": str(tmp_path / "maps" / "temp_2m_f006.png")},
        "skipped": {},
    }
    assert sorted(p.name for p in record.parent.iterdir()) == ["record.json"]


def test_the_agent_s_drawing_script_draws_the_maps(tmp_path, map_data):
    """The script the agent's task runs, with the Python of the tests."""
    plot_dir = tmp_path / "tools" / "plots"
    plot_dir.mkdir(parents=True)
    (plot_dir / "natural_earth").symlink_to(map_data)
    paths = write_upp(tmp_path / "upp", lambert)
    script = _PlotBehavior._draw_time.func(
        _PlotBehavior(),
        str(plot_dir),
        {name: str(path) for name, path in paths.items()},
        str(tmp_path / "maps"),
        str(tmp_path / ".time-0.json"),
    )
    done = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    record = json.loads((tmp_path / ".time-0.json").read_text())
    assert record["skipped"] == {} and len(record["images"]) == len(SPECS["maps"])
    # matplotlib's settings are kept in the plot directory
    assert (plot_dir / "matplotlib").is_dir()
