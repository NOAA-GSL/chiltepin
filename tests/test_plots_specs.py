# SPDX-License-Identifier: Apache-2.0
"""Tests of the plot agent's maps, as maps.yaml says them, and their checks."""

import copy

import numpy as np
import pytest
import yaml
from matplotlib import colormaps
from matplotlib.colors import to_rgba

from chiltepin.agents.plots import _specs

RAW = yaml.safe_load(_specs.SPECS.read_text())
# pygraf's maps the agent draws, by its names: variable_level
MAPS = {
    "temp_2m",
    "dewp_2m",
    "rh_2m",
    "wspeed_10m",
    "gust_10m",
    "pres_msl",
    "acpcp_sfc",
    "pwtr_sfc",
    "hpbl_sfc",
    "vis_sfc",
    "snod_sfc",
    "weasd_sfc",
    "lhtfl_sfc",
    "shtfl_sfc",
    "cref_sfc",
    "1ref_1000m",
    "cape_sfc",
    "cape_mu",
    "cin_sfc",
    "hlcy_sr01",
    "hlcy_sr03",
    "hlcy_mx25",
    "ceil_ua",
    "cloudcover_total",
    "cloudcover_low",
    "cloudcover_mid",
    "cloudcover_high",
    "vort_500mb",
    "wspeed_250mb",
    "temp_850mb",
    "temp_700mb",
    "temp_500mb",
    "vvel_700mb",
    "rh_850mb",
}


def write(tmp_path, content):
    path = tmp_path / "maps.yaml"
    path.write_text(yaml.safe_dump(content))
    return path


def minimal():
    """A small valid file of maps, to break in the tests."""
    return {
        "fields": {
            "t": {"file": "POSTTWO", "keys": {"discipline": 0, "level": 2}},
            "u": {"file": "POSTTWO", "keys": {"parameterNumber": 2}},
            "v": {"file": "POSTTWO", "keys": {"parameterNumber": 3}},
        },
        "winds": {"10m": {"u": "u", "v": "v"}},
        "maps": {
            "m": {
                "field": "t",
                "title": "T",
                "unit": "K",
                "levels": [1, 2],
                "ticks": 0,
                "colors": [{"hex": ["#000000", "#111111", "#222222"]}],
            }
        },
    }


# The packaged maps


def test_the_packaged_maps_load():
    specs = _specs.load()
    assert set(specs["maps"]) == MAPS
    assert set(specs) == {"fields", "winds", "maps"}
    # Anchors' pieces are left out
    assert not any(name.startswith("_") for name in specs)


@pytest.mark.parametrize("name", sorted(MAPS))
def test_each_map_has_one_more_color_than_levels(name):
    spec = _specs.load()["maps"][name]
    assert len(_specs.colors(spec["colors"])) == len(_specs.levels(spec["levels"])) + 1


def test_the_maps_read_their_fields_from_the_files_pygraf_does():
    specs = _specs.load()
    upper = {"vort_500mb", "wspeed_250mb", "temp_850mb", "temp_700mb"}
    upper |= {"temp_500mb", "vvel_700mb", "rh_850mb"}
    for name, spec in specs["maps"].items():
        field = spec.get("field") or specs["winds"][spec["vector"]]["u"]
        expected = "POSTPRS" if name in upper else "POSTTWO"
        assert specs["fields"][field]["file"] == expected, name


def test_pygraf_s_temperature_colors():
    # tsfc_colors, as pygraf makes them
    expected = np.concatenate(
        (
            colormaps["Purples"].resampled(16)([14, 12, 8, 6, 4, 2]),
            colormaps["gist_ncar"].resampled(128)(
                [15, 20, 25, 33, 50, 60, 70, 80, 85, 90, 115]
            ),
            colormaps["Greys"].resampled(15)([2, 4, 6, 8]),
        )
    )
    spec = _specs.load()["maps"]["temp_2m"]
    assert np.array_equal(_specs.colors(spec["colors"]), expected)
    assert list(_specs.levels(spec["levels"])) == list(range(-50, 141, 10))
    assert spec["unit"] == "F"


def test_the_upper_air_temperatures_have_a_color_above_their_levels():
    spec = _specs.load()["maps"]["temp_500mb"]
    colors = _specs.colors(spec["colors"])
    assert len(_specs.levels(spec["levels"])) == 32
    assert np.array_equal(colors[-1], colormaps["gist_ncar"].resampled(128)(127))


# Levels, ticks, colors and conversions


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ([1, 2.5, 4], [1, 2.5, 4]),
        ({"arange": [0, 10, 5]}, [0, 5]),
        ({"ranges": [[0, 2, 1], [2, 7, 2]]}, [0, 1, 2, 4, 6]),
    ],
)
def test_levels(value, expected):
    assert list(_specs.levels(value)) == expected


@pytest.mark.parametrize(
    "value",
    [
        [],
        [1, True],
        "1, 2",
        {"arange": [0, 10]},
        {"arange": [0, 10, 0]},
        {"arange": [0, 10, -1]},
        {"arange": [0, 10, "1"]},
        {"ranges": []},
        {"ranges": [0, 10, 1]},
        {"other": [0, 10, 1]},
        {"arange": [0, 10, 1], "ranges": []},
        {"arange": [10, 0, 1]},
        [2, 1],
        [1, 1],
    ],
)
def test_wrong_levels_are_refused(value):
    with pytest.raises(ValueError, match="levels must"):
        _specs.levels(value)


def test_ticks_as_pygraf_picks_them():
    values = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    # As pygraf's, up to the last level and 1 more, which matplotlib leaves out
    assert list(_specs.ticks(values, 1)) == [0, 1, 2, 3]
    assert list(_specs.ticks(values, 0)) == list(values)
    assert list(_specs.ticks(values, -2)) == [0, 1.0, 2.0]
    assert list(_specs.ticks(np.array([0.123456]), 0)) == [0.1235]


def test_colors_of_each_kind_of_piece():
    colors = _specs.colors(
        [
            {"hex": ["#ff0000"]},
            {"cmap": "Greys", "n": 2, "index": [0], "repeat": 2},
            {"cmap": "Greys", "n": 3, "range": [2, 0, -1]},
        ]
    )
    greys = colormaps["Greys"]
    assert np.allclose(colors[0], to_rgba("#ff0000"))
    assert np.allclose(colors[1], greys.resampled(2)(0))
    assert np.allclose(colors[2], greys.resampled(2)(0))
    assert np.allclose(colors[3:], greys.resampled(3)([2, 1]))


@pytest.mark.parametrize(
    ("name", "value", "expected"),
    [
        ("k_to_f", 273.15, 32),
        ("k_to_c", 273.15, 0),
        ("ms_to_kt", 1, 1.9438),
        ("pa_to_hpa", 100000, 1000),
        ("kgm2_to_in", 100, 3.937),
        ("m_to_in", 1, 39.3701),
        ("m_to_mi", 1609.344, 1),
        ("m_to_kft", 304.8, 1),
        ("m_to_dm", 5500, 550),
        ("vort_scale", 1e-4, 10),
        ("vvel_scale", -1.5, 15),
    ],
)
def test_conversions(name, value, expected):
    assert _specs.CONVERSIONS[name](np.array([value]))[0] == pytest.approx(expected)


# Checks of the file


def test_a_minimal_file_loads(tmp_path):
    specs = _specs.load(write(tmp_path, minimal()))
    assert specs["maps"]["m"]["title"] == "T"


def test_names_are_read_as_strings(tmp_path):
    content = minimal()
    content["winds"] = {10: {"u": "u", "v": "v"}}
    content["maps"] = {1: content["maps"]["m"]}
    specs = _specs.load(write(tmp_path, content))
    assert list(specs["winds"]) == ["10"]
    assert list(specs["maps"]) == ["1"]


def broken(change):
    content = minimal()
    change(content)
    return content


def set_map(**changes):
    def change(content):
        content["maps"]["m"].update(changes)

    return change


def drop_map_key(key):
    def change(content):
        del content["maps"]["m"][key]

    return change


def set_overlay(kind, **entry):
    def change(content):
        content["maps"]["m"][kind] = [entry]

    return change


HATCH = {"field": "t", "levels": [0, 1], "hatch": "..."}
CONTOUR = {"field": "t", "levels": [1]}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda c: c.update(maps=[]), "maps must be a non-empty mapping"),
        (lambda c: c.pop("winds"), "must have fields, winds and maps"),
        (lambda c: c.update(extra={}), "must have fields, winds and maps"),
        (lambda c: c.update(maps={}), "maps must be a non-empty mapping"),
        (lambda c: c.update(winds=[1]), "winds must be a non-empty mapping"),
        (
            lambda c: c["fields"].update(t={"file": "POSTNAT", "keys": {"level": 2}}),
            "Field t must have a file",
        ),
        (
            lambda c: c["fields"].update(t={"file": "POSTTWO", "keys": {}}),
            "Field t must have a file",
        ),
        (
            lambda c: c["fields"].update(t={"file": "POSTTWO", "keys": {"name": 1}}),
            "Field t must have a file",
        ),
        (
            lambda c: c["fields"].update(t={"file": "POSTTWO", "keys": {"level": "2"}}),
            "Field t must have a file",
        ),
        (
            lambda c: c["fields"].update(
                t={"file": "POSTTWO", "keys": {"level": True}}
            ),
            "Field t must have a file",
        ),
        (lambda c: c["fields"].update(t={"file": "POSTTWO"}), "Field t must have"),
        (lambda c: c["fields"].update(t=["POSTTWO"]), "Field t must have"),
        (lambda c: c["winds"].update(w={"u": "u"}), "Wind w must have a u and v"),
        (lambda c: c["winds"].update(w={"u": "u", "v": "x"}), "Wind w must have"),
        (lambda c: c["winds"].update(w=["u", "v"]), "Wind w must have"),
        (lambda c: c["maps"].update(m=["t"]), "Map m must have only"),
        (set_map(other=1), "Map m must have only"),
        (set_map(vector="10m"), "needs a field or a vector, and not both"),
        (drop_map_key("field"), "needs a field or a vector"),
        (set_map(field="x"), "names no field of fields, 'x'"),
        (
            lambda c: (c["maps"]["m"].pop("field"), c["maps"]["m"].update(vector="x")),
            "vector names no wind of winds",
        ),
        (set_map(minus="x"), "minus names no field"),
        (set_map(wind="x"), "wind names no wind"),
        (set_map(convert="c_to_k"), "convert must be one of"),
        (drop_map_key("title"), "needs a title"),
        (set_map(unit=""), "needs a unit"),
        (set_map(levels=[2, 1]), "Map m: levels must increase"),
        (set_map(ticks=1.5), "ticks must be an integer"),
        (set_map(ticks=True), "ticks must be an integer"),
        (set_map(colors=[]), "needs colors"),
        (set_map(colors={"hex": ["#000000"]}), "needs colors"),
        (
            set_map(colors=[{"hex": ["#000000"]}]),
            "has 1 colors, but its 2 levels need 3",
        ),
        (set_map(colors=[{"hex": "#000000"}]), "hex must be a list of #rrggbb"),
        (set_map(colors=[{"hex": ["red"]}]), "hex must be a list of #rrggbb"),
        (set_map(colors=[{"hex": []}]), "hex must be a list of #rrggbb"),
        (set_map(colors=[["#000000"]]), "each piece of colors must be"),
        (
            set_map(colors=[{"cmap": "Greys", "n": 3, "index": [0], "lut": 1}]),
            "each piece of colors must be",
        ),
        (set_map(colors=[{"n": 3, "index": [0, 1, 2]}]), "needs a cmap and n"),
        (
            set_map(colors=[{"cmap": "Greys", "n": 0, "index": [0, 1, 2]}]),
            "needs a cmap and n",
        ),
        (
            set_map(colors=[{"cmap": "Greys", "n": True, "index": [0, 1, 2]}]),
            "needs a cmap and n",
        ),
        (set_map(colors=[{"cmap": "Greys", "n": 3}]), "needs index or range"),
        (
            set_map(
                colors=[{"cmap": "Greys", "n": 3, "index": [0], "range": [0, 3, 1]}]
            ),
            "needs index or range",
        ),
        (
            set_map(colors=[{"cmap": "Greys", "n": 3, "index": []}]),
            "index must be a list of integers",
        ),
        (
            set_map(colors=[{"cmap": "Greys", "n": 3, "index": [0.5]}]),
            "index must be a list of integers",
        ),
        (set_map(colors=[{"cmap": "Greys", "n": 3, "range": [0, 3]}]), "range must be"),
        (
            set_map(colors=[{"cmap": "Greys", "n": 3, "range": [0, 3, 0]}]),
            "range must be",
        ),
        (
            set_map(colors=[{"cmap": "Greys", "n": 3, "range": [3, 0, 1]}]),
            "range must be",
        ),
        (
            set_map(colors=[{"cmap": "Greys", "n": 3, "index": [0], "repeat": 0}]),
            "repeat must be a positive integer",
        ),
        (set_map(contours={"field": "t"}), "contours must be a list"),
        (set_overlay("contours", **CONTOUR, hatch="..."), "each of contours must"),
        (set_overlay("contours", field="x", levels=[1]), "contours names no field"),
        (set_overlay("contours", field="t", levels=[]), "Map m: levels must"),
        (set_overlay("contours", **CONTOUR, convert="x"), "convert must be one of"),
        (set_overlay("contours", **CONTOUR, title=""), "title must be a non-empty"),
        (set_overlay("contours", **CONTOUR, title="T"), "a contours with a title"),
        (set_overlay("contours", **CONTOUR, unit="K"), "a contours with a title"),
        (set_overlay("contours", **CONTOUR, colors=1), "colors must be a non-empty"),
        (set_overlay("contours", **CONTOUR, linewidths=0), "linewidths must be"),
        (set_overlay("contours", **CONTOUR, linewidths="1"), "linewidths must be"),
        (set_overlay("contours", **CONTOUR, labels="no"), "labels must be true"),
        (set_overlay("hatches", **CONTOUR, hatch="..."), "a hatch needs two levels"),
        (set_overlay("hatches", field="t", levels=[0, 1]), "a hatch needs its hatch"),
        (set_overlay("hatches", **HATCH, colors="k"), "each of hatches must"),
        (set_overlay("hatches", **{**HATCH, "hatch": ""}), "hatch must be a non-empty"),
    ],
)
def test_mistakes_are_refused(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        _specs.load(write(tmp_path, broken(change)))


def test_a_file_that_is_not_a_mapping_is_refused(tmp_path):
    path = tmp_path / "maps.yaml"
    path.write_text("- a\n")
    with pytest.raises(ValueError, match="must hold a mapping"):
        _specs.load(path)


def test_overlays_with_their_settings_load(tmp_path):
    content = minimal()
    content["maps"]["m"]["contours"] = [
        {
            **CONTOUR,
            "title": "T",
            "unit": "K",
            "colors": "k",
            "linewidths": 0.5,
            "labels": False,
            "convert": "k_to_c",
        }
    ]
    content["maps"]["m"]["hatches"] = [{**HATCH, "title": "H", "unit": "K"}]
    specs = _specs.load(write(tmp_path, copy.deepcopy(content)))
    assert specs["maps"]["m"]["hatches"][0]["hatch"] == "..."
