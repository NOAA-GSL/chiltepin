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
    # The 0.25 degree grid is hourly to 120 hours, then every 3 hours, at
    # every cycle
    hours = C.hours_at(gfs["grids"]["0p25"], 6)
    assert hours[:3] == [0, 1, 2] and 121 not in hours and hours[-1] == 384
    assert len(hours) == 121 + (384 - 120) // 3
    assert len(gfs["grids"]["0p25"]["hours"]) == 1
    for grid in ("0p50", "1p00"):
        assert C.hours_at(gfs["grids"][grid], 0) == list(range(0, 385, 3))
    assert gfs["stores"]["nomads"]["keeps_days"] == 10
    assert gfs["stores"]["aws"]["keeps_days"] is None


def test_the_catalog_has_hrrr_and_rap_hourly_with_longer_runs_four_times_a_day():
    catalog = C.load()
    assert list(catalog) == ["GFS", "HRRR", "RAP"]
    hrrr, rap = catalog["HRRR"], catalog["RAP"]
    for source in (hrrr, rap):
        assert source["cycles"] == list(range(24))
        assert source["format"] == "grib2"
        assert list(source["stores"]) == ["aws", "nomads"]
        assert source["stores"]["nomads"]["keeps_days"] == 2
    assert list(hrrr["grids"]) == ["wrfprs", "wrfnat"]
    assert hrrr["default_grid"] == "wrfprs"
    assert list(rap["grids"]) == ["wrfnat", "awp130pgrb", "awip32"]
    assert rap["default_grid"] == "wrfnat"
    for grid in hrrr["grids"].values():
        assert C.hours_at(grid, 12) == list(range(49))
        assert C.hours_at(grid, 13) == list(range(19))
    for grid in rap["grids"].values():
        assert C.hours_at(grid, 21) == list(range(52))
        assert C.hours_at(grid, 0) == list(range(22))
    assert C.location(hrrr["stores"]["aws"], at("2014073000")) == (
        "https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{yyyymmdd}/conus"
    )
    assert C.location(hrrr["stores"]["aws"], at("2014072923")) is None
    assert C.location(rap["stores"]["aws"], at("2021022123")) is None
    assert C.fill(rap["grids"]["awip32"]["files"][0], at("2024060103"), 7) == (
        "rap.t03z.awip32f07.grib2"
    )


def test_hours_by_cycle_hour_take_the_first_rule_that_holds_it():
    rules = C.hour_rules(
        [
            {"cycles": [12, 0], "ranges": [[0, 6, 3]]},
            {"cycles": [0], "ranges": [[0, 99, 1]]},
            {"cycles": [6], "ranges": [[0, 2, 1]]},
        ]
    )
    assert rules[0] == {"cycles": [0, 12], "hours": [0, 3, 6]}
    grid = {"hours": rules}
    assert C.hours_at(grid, 0) == [0, 3, 6]
    assert C.hours_at(grid, 6) == [0, 1, 2]
    # A cycle no rule holds has no forecasts
    assert C.hours_at(grid, 18) == []
    # Plain ranges, and none, are for every cycle
    assert C.hour_rules([[0, 3, 3]]) == [{"cycles": None, "hours": [0, 3]}]
    assert C.hour_rules([]) == [{"cycles": None, "hours": []}]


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
    catalog = C.load()
    nomads = catalog["GFS"]["stores"]["nomads"]
    now = dt.datetime(2024, 6, 11, 12, tzinfo=UTC)
    # Ten days' directories, today's among them, whatever the cycles' hours
    assert C.kept(nomads, at("2024060200"), now)
    assert not C.kept(nomads, at("2024060118"), now)
    assert C.kept(catalog["GFS"]["stores"]["aws"], at("2021010100"), now)
    # HRRR's NOMADS keeps today's and yesterday's
    hrrr = catalog["HRRR"]["stores"]["nomads"]
    early = dt.datetime(2024, 6, 11, 1, tzinfo=UTC)
    assert C.kept(hrrr, at("2024061000"), early)
    assert not C.kept(hrrr, at("2024060923"), early)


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


# A small catalog written here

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
        "hours": [{"cycles": None, "hours": [0, 3, 6]}],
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


@pytest.mark.parametrize(
    ("path", "where"),
    [
        (("grids", "g", "files"), "The catalog's X g file"),
        (("stores", "web", "locations", 0, "url"), "The catalog's X web url"),
    ],
)
def test_a_catalog_template_with_a_name_it_may_not_use_is_refused(
    tmp_path, path, where
):
    catalog = yaml.safe_load(yaml.safe_dump(GOOD))
    place = catalog["X"]
    for key in path[:-1]:
        place = place[key]
    place[path[-1]] = ["{member}"] if path[-1] == "files" else "https://x/{member}"
    with pytest.raises(ValueError, match=f"^{where} uses {{member}}"):
        C.load(write(tmp_path, catalog))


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
