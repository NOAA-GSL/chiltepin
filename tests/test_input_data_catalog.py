# SPDX-License-Identifier: Apache-2.0
"""Tests of the input data agent's catalog of sources, grids and stores."""

import datetime as dt

import pytest
import yaml

from chiltepin.agents.data import _catalog as C

UTC = dt.timezone.utc


def at(text):
    return C.parse_cycle(text)


def test_the_catalog_has_gfs_on_aws_and_nomads():
    catalog = C.load()
    gfs = catalog["GFS"]
    assert gfs["cycles"] == [0, 6, 12, 18]
    assert gfs["default_grid"] == "0p25"
    assert list(gfs["stores"]) == ["aws", "nomads"]
    # The 0.25 degree grid is hourly to 120 hours, then every 3 hours
    hours = gfs["grids"]["0p25"]["hours"]
    assert hours[:3] == [0, 1, 2] and 121 not in hours and hours[-1] == 384
    assert len(hours) == 121 + (384 - 120) // 3
    for grid in ("0p50", "1p00"):
        assert gfs["grids"][grid]["hours"] == list(range(0, 385, 3))
    assert gfs["stores"]["nomads"]["keeps_days"] == 10
    assert gfs["stores"]["aws"]["keeps_days"] is None


def test_gfs_on_aws_moved_under_atmos_with_v16():
    aws = C.load()["GFS"]["stores"]["aws"]
    base = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{yyyymmdd}/{hh}"
    assert C.location(aws, at("2024060112")) == f"{base}/atmos"
    assert C.location(aws, at("2021032212")) == f"{base}/atmos"
    assert C.location(aws, at("2021032206")) == base
    assert C.location(aws, at("2021010100")) == base
    # The bucket starts in 2021
    assert C.location(aws, at("2020123118")) is None


def test_a_store_keeps_cycles_for_its_days():
    nomads = C.load()["GFS"]["stores"]["nomads"]
    now = dt.datetime(2024, 6, 11, 12, tzinfo=UTC)
    assert C.kept(nomads, at("2024060112"), now)
    assert not C.kept(nomads, at("2024060106"), now)
    assert C.kept(C.load()["GFS"]["stores"]["aws"], at("2021010100"), now)


def test_templates_are_filled_with_the_cycle_and_hour():
    cycle = at("2024060106")
    assert C.fill("gfs.t{hh}z.pgrb2.0p25.f{fcst_hr:03d}", cycle, 9) == (
        "gfs.t06z.pgrb2.0p25.f009"
    )
    assert C.fill("{yyyy}/{mm}/{dd}/{yyyymmdd}/{yyyymmddhh}", cycle, 0) == (
        "2024/06/01/20240601/2024060106"
    )


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("20240601", "not a time written as YYYYMMDDHH"),
        ("2024060112a", "not a time written as YYYYMMDDHH"),
        (2024060112, "not a time written as YYYYMMDDHH"),
        ("2024063112", "not a real time"),
        ("2024060124", "not a real time"),
    ],
)
def test_a_cycle_must_be_a_real_hour(text, message):
    with pytest.raises(ValueError, match=message):
        C.parse_cycle(text)


def test_cycles_are_utc_and_written_back_alike():
    cycle = C.parse_cycle("2024060112")
    assert cycle == dt.datetime(2024, 6, 1, 12, tzinfo=UTC)
    assert C.format_cycle(cycle) == "2024060112"


@pytest.mark.parametrize(
    ("template", "message"),
    [
        ("", "non-empty string"),
        (7, "non-empty string"),
        ("gfs.{hh", "not a valid template"),
        ("gfs.{member}", "uses {member}"),
        ("gfs.{0}", "uses {0}"),
        ("gfs.{hh!r}", "uses {hh}"),
        ("gfs.{yyyy:03d}", "invalid format"),
    ],
)
def test_a_template_uses_only_the_names_it_may(template, message):
    with pytest.raises(ValueError, match=message):
        C.check_template(template, "The file")


def test_hours_are_the_ranges_together():
    assert C.hours_of([[0, 6, 3], [6, 12, 6], [13, 13, 1]]) == [0, 3, 6, 12, 13]


# Catalogs written here, each wrong in one way

GOOD = {
    "X": {
        "cycles": [0, 12],
        "default_grid": "g",
        "grids": {"g": {"hours": [[0, 6, 3]], "files": ["x.t{hh}z.f{fcst_hr:02d}"]}},
        "stores": {
            "web": {
                "locations": [
                    {"url": "https://x/new/{yyyymmdd}/", "from": "2020010100"},
                    {"url": "https://x/old/{yyyymmdd}", "until": 2019123112},
                ]
            }
        },
    }
}


def write(tmp_path, catalog):
    path = tmp_path / "catalog.yaml"
    path.write_text(yaml.safe_dump(catalog))
    return path


def test_a_catalog_written_here_is_loaded(tmp_path):
    catalog = C.load(write(tmp_path, GOOD))
    x = catalog["X"]
    assert x["description"] == "X"
    assert x["grids"]["g"] == {
        "description": "",
        "hours": [0, 3, 6],
        "files": ["x.t{hh}z.f{fcst_hr:02d}"],
    }
    old, new = x["stores"]["web"]["locations"][1], x["stores"]["web"]["locations"][0]
    # A trailing slash is dropped, and a cycle written as a number is read
    assert new["url"] == "https://x/new/{yyyymmdd}"
    assert old["until"] == at("2019123112") and old["from"] is None
    assert x["stores"]["web"] == {
        "description": "",
        "keeps_days": None,
        "locations": [new, old],
    }


def changed(path, value):
    """Return GOOD with the value at a path of keys and indexes replaced or removed."""
    catalog = yaml.safe_load(yaml.safe_dump(GOOD))
    where = catalog
    for key in path[:-1]:
        where = where[key]
    if value is DELETE:
        del where[path[-1]]
    else:
        where[path[-1]] = value
    return catalog


DELETE = object()


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("X",), "text", "must be a mapping"),
        (("X", "extra"), 1, "unknown keys: extra"),
        (("X", "cycles"), DELETE, "needs cycles"),
        (("X", "cycles"), [], "cycles must be a list"),
        (("X", "cycles"), [24], "cycle must be a whole number from 0 to 23"),
        (("X", "cycles"), [True], "cycle must be a whole number"),
        (("X", "grids"), {}, "grids must be a mapping"),
        (("X", "default_grid"), "h", "default_grid 'h' is not one of its grids"),
        (("X", "stores"), [], "stores must be a mapping"),
        (("X", "grids", "g", "hours"), [], "hours must be a list"),
        (("X", "grids", "g", "hours"), [[0, 6]], r"\[first, last, step\] ranges"),
        (("X", "grids", "g", "hours"), [[6, 0, 1]], "holds no hour"),
        (("X", "grids", "g", "hours"), [[0, 6, 0]], "holds no hour"),
        (("X", "grids", "g", "hours"), [[0, -6, 1]], "whole number from 0"),
        (("X", "grids", "g", "files"), [], "files must be a list"),
        (("X", "grids", "g", "files"), ["{nope}"], "uses {nope}"),
        (("X", "grids", "g", "files"), ["a/{hh}"], "must be a file name"),
        (("X", "stores", "web", "keeps_days"), 0, "keeps_days must be"),
        (("X", "stores", "web", "locations"), [], "locations must be a list"),
        (("X", "stores", "web", "locations", 0, "url"), "{nope}", "uses {nope}"),
        (("X", "stores", "web", "locations", 0, "from"), "2020", "YYYYMMDDHH"),
        (("X", "stores", "web", "locations", 1, "from"), 2020010100, "ends before"),
    ],
)
def test_a_catalog_that_is_wrong_is_refused(tmp_path, path, value, message):
    with pytest.raises(ValueError, match=message):
        C.load(write(tmp_path, changed(path, value)))


def test_an_empty_catalog_is_refused(tmp_path):
    with pytest.raises(ValueError, match="has no sources"):
        C.load(write(tmp_path, {}))


def test_a_store_location_for_a_cycle_in_its_bounds():
    store = {
        "locations": [
            {"url": "new", "from": at("2020010100"), "until": None},
            {"url": "mid", "from": at("2019010100"), "until": at("2019123118")},
        ],
        "keeps_days": None,
    }
    assert C.location(store, at("2020060100")) == "new"
    assert C.location(store, at("2019060100")) == "mid"
    assert C.location(store, at("2018060100")) is None
    # A cycle after the end of the only location it could be in
    ended = {"locations": [store["locations"][1]], "keeps_days": None}
    assert C.location(ended, at("2020060100")) is None
