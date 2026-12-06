# SPDX-License-Identifier: Apache-2.0
"""Tests of input data requests: their checks, and the files each one needs."""

import datetime as dt
import os

import pytest

from chiltepin.agents.data import _catalog, _request

CATALOG = _catalog.load()
# A fixed now, so which stores keep a cycle does not depend on the day
NOW = dt.datetime(2024, 6, 5, 12, tzinfo=dt.timezone.utc)
AWS = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
NOMADS = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod"

REQUEST = {
    "yyyymmddhh": "2024060112",
    "ics_or_lbcs": "both",
    "forecast_length": 12,
    "lbc_interval_hours": 6,
    "output_path": "/stage",
}


def plan(**changes):
    request = {**REQUEST, **changes}
    for key in [key for key, value in changes.items() if value is None]:
        del request[key]
    return _request.plan(request, CATALOG, NOW)


def names(result, cycle=0):
    return [(f["role"], f["forecast_hour"]) for f in result["cycles"][cycle]["files"]]


def test_a_run_s_initial_and_boundary_conditions():
    result = plan()
    assert {key: value for key, value in result.items() if key != "cycles"} == {
        "source": "GFS",
        "grid": "0p25",
        "ics_or_lbcs": "both",
        "time_offset_hours": 0,
        "output_path": "/stage",
        "stores": ["aws", "nomads"],
        "forecast_length": 12,
        "lbc_interval_hours": 6,
    }
    (cycle,) = result["cycles"]
    assert cycle["cycle"] == cycle["source_cycle"] == "2024060112"
    assert cycle["skipped"] == {}
    # The boundaries start one interval after the start
    assert names(result) == [("ics", 0), ("lbcs", 6), ("lbcs", 12)]
    first, _, last = cycle["files"]
    assert first == {
        "role": "ics",
        "forecast_hour": 0,
        "valid_time": "2024-06-01T12:00:00Z",
        "name": "gfs.t12z.pgrb2.0p25.f000",
        "format": "grib2",
        "path": "/stage/2024060112/ics/gfs.t12z.pgrb2.0p25.f000",
        "candidates": [
            {
                "store": "aws",
                "url": f"{AWS}/gfs.20240601/12/atmos/gfs.t12z.pgrb2.0p25.f000",
            },
            {
                "store": "nomads",
                "url": f"{NOMADS}/gfs.20240601/12/atmos/gfs.t12z.pgrb2.0p25.f000",
            },
        ],
    }
    assert last["path"] == "/stage/2024060112/lbcs/gfs.t12z.pgrb2.0p25.f012"
    assert last["valid_time"] == "2024-06-02T00:00:00Z"


def test_only_the_initial_or_boundary_conditions():
    ics = plan(ics_or_lbcs="ICS", forecast_length=None, lbc_interval_hours=None)
    assert names(ics) == [("ics", 0)]
    assert ics["ics_or_lbcs"] == "ics" and "forecast_length" not in ics
    # The run's length may be given anyway
    assert names(plan(ics_or_lbcs="ics")) == [("ics", 0)]
    lbcs = plan(ics_or_lbcs=" lbcs ")
    assert names(lbcs) == [("lbcs", 6), ("lbcs", 12)]
    assert lbcs["ics_or_lbcs"] == "lbcs"


def test_an_offset_takes_an_earlier_cycle_s_forecast():
    result = plan(time_offset_hours=6)
    (cycle,) = result["cycles"]
    assert (cycle["cycle"], cycle["source_cycle"]) == ("2024060112", "2024060106")
    assert names(result) == [("ics", 6), ("lbcs", 12), ("lbcs", 18)]
    ics = cycle["files"][0]
    assert ics["name"] == "gfs.t06z.pgrb2.0p25.f006"
    # Staged under the run's own cycle, valid at its start
    assert ics["path"] == "/stage/2024060112/ics/gfs.t06z.pgrb2.0p25.f006"
    assert ics["valid_time"] == "2024-06-01T12:00:00Z"


def test_a_range_of_cycles():
    result = plan(
        yyyymmddhh=None,
        first_cycle=2024060100,
        last_cycle="2024060200",
        cycle_frequency_hours=12,
        ics_or_lbcs="ics",
    )
    cycles = [cycle["cycle"] for cycle in result["cycles"]]
    assert cycles == ["2024060100", "2024060112", "2024060200"]
    assert result["cycles"][1]["files"][0]["path"] == (
        "/stage/2024060112/ics/gfs.t12z.pgrb2.0p25.f000"
    )
    # A range of one cycle
    one = plan(
        yyyymmddhh=None,
        first_cycle="2024060100",
        last_cycle="2024060100",
        cycle_frequency_hours=6,
    )
    assert [cycle["cycle"] for cycle in one["cycles"]] == ["2024060100"]


def test_a_coarser_grid_and_the_stores_asked_for():
    result = plan(grid="1p00", stores=["nomads"])
    assert result["grid"] == "1p00" and result["stores"] == ["nomads"]
    ics = result["cycles"][0]["files"][0]
    assert ics["name"] == "gfs.t12z.pgrb2.1p00.f000"
    assert [c["store"] for c in ics["candidates"]] == ["nomads"]


def test_names_are_matched_in_any_case():
    result = plan(source=" gfs ", grid="1P00", stores=["NOMADS", " aws"])
    assert (result["source"], result["grid"]) == ("GFS", "1p00")
    assert result["stores"] == ["nomads", "aws"]


def test_stores_of_a_request_s_own():
    result = plan(
        grid="1p00",
        ics_or_lbcs="ics",
        stores=[
            {"name": "mirror", "url": "https://mirror.example/gfs/{yyyymmdd}/{hh}/"},
            "aws",
            {
                "path": "~/archive/{yyyy}/{yyyymmddhh}",
                "file_names": ["gfs.{yyyymmddhh}.f{fcst_hr:03d}.grb2"],
            },
        ],
    )
    home = os.path.expanduser("~")
    assert result["stores"] == [
        {
            "name": "mirror",
            "url": "https://mirror.example/gfs/{yyyymmdd}/{hh}",
            "file_names": ["gfs.t{hh}z.pgrb2.1p00.f{fcst_hr:03d}"],
        },
        "aws",
        {
            "name": "store 3",
            "path": f"{home}/archive/{{yyyy}}/{{yyyymmddhh}}",
            "file_names": ["gfs.{yyyymmddhh}.f{fcst_hr:03d}.grb2"],
        },
    ]
    (cycle,) = result["cycles"]
    # A store of a request's own is never skipped
    assert cycle["skipped"] == {}
    (ics,) = cycle["files"]
    # Staged under the catalog's name, wherever it comes from
    assert ics["path"] == "/stage/2024060112/ics/gfs.t12z.pgrb2.1p00.f000"
    assert ics["candidates"] == [
        {
            "store": "mirror",
            "url": "https://mirror.example/gfs/20240601/12/gfs.t12z.pgrb2.1p00.f000",
        },
        {
            "store": "aws",
            "url": f"{AWS}/gfs.20240601/12/atmos/gfs.t12z.pgrb2.1p00.f000",
        },
        {
            "store": "store 3",
            "source_path": f"{home}/archive/2024/2024060112/gfs.2024060112.f000.grb2",
        },
    ]
    # A store of its own may have a cycle no catalog store has
    old = plan(
        yyyymmddhh="2019060100",
        ics_or_lbcs="ics",
        stores=[{"path": "/data/{yyyymmdd}"}, "aws"],
    )
    assert old["cycles"][0]["skipped"] == {"aws": "aws has no files of 2019060100"}
    assert old["cycles"][0]["files"][0]["candidates"] == [
        {"store": "store 1", "source_path": "/data/20190601/gfs.t00z.pgrb2.0p25.f000"}
    ]


@pytest.mark.parametrize(
    ("store", "message"),
    [
        ({"url": "https://x", "colour": "red"}, "Store 1 has unknown keys: colour"),
        ({"name": "x"}, "needs one of url and path"),
        ({"url": "https://x", "path": "/x"}, "needs one of url and path"),
        ({"url": "ftp://x/{yyyymmdd}"}, "url must start with http:// or https://"),
        ({"url": "https://x/{member}"}, "Store 1 url uses {member}"),
        ({"url": "https://me:secret@x/gfs"}, "must not hold a user name or password"),
        ({"path": "data/{yyyymmdd}"}, "path must be absolute"),
        ({"path": "/x", "name": " "}, "name must be a non-empty string"),
        ({"path": "/x", "name": 3}, "name must be a non-empty string"),
        ({"path": "/x", "file_names": "gfs"}, "file_names must be a list of 1 file"),
        ({"path": "/x", "file_names": ["a", "b"]}, "file_names must be a list of 1"),
        ({"path": "/x", "file_names": ["{nope}"]}, "Store 1 file name uses {nope}"),
        ({"path": "/x", "file_names": ["a/b"]}, "must not hold a /"),
        (
            {"path": "/x", "name": "AWS"},
            r"names a store more than once: \['AWS', 'aws'\]",
        ),
    ],
)
def test_a_store_of_a_request_s_own_that_is_wrong_is_refused(store, message):
    stores = [store, "aws"] if store.get("name") == "AWS" else [store]
    with pytest.raises(ValueError, match=message):
        plan(stores=stores)


def test_an_at_sign_past_a_url_s_host_is_fine():
    stores = [{"url": "https://host.example?for=me@example.org"}]
    assert plan(stores=stores)["stores"][0]["url"] == stores[0]["url"]


def test_a_request_with_too_many_files_is_refused():
    # 980 12-hourly runs, each with 49 files
    with pytest.raises(ValueError, match="needs 48020 files, more than the 10000"):
        plan(
            yyyymmddhh=None,
            first_cycle="2024010100",
            last_cycle="2025050412",
            cycle_frequency_hours=12,
            lbc_interval_hours=1,
            forecast_length=48,
        )


def test_stores_that_cannot_have_a_cycle_are_skipped():
    # Older than NOMADS keeps
    old = plan(yyyymmddhh="2024052012")
    assert old["cycles"][0]["skipped"] == {
        "nomads": "nomads keeps only the last 10 days"
    }
    ics = old["cycles"][0]["files"][0]
    assert [c["store"] for c in ics["candidates"]] == ["aws"]
    # Before GFS v16, on AWS, the files are not under atmos/
    assert ics["candidates"][0]["url"] == (
        f"{AWS}/gfs.20240520/12/atmos/gfs.t12z.pgrb2.0p25.f000"
    )
    v15 = plan(yyyymmddhh="2021030100", ics_or_lbcs="ics")
    assert v15["cycles"][0]["files"][0]["candidates"] == [
        {"store": "aws", "url": f"{AWS}/gfs.20210301/00/gfs.t00z.pgrb2.0p25.f000"}
    ]
    # Before AWS has GFS, no store has it
    older = plan(yyyymmddhh="2020060100", ics_or_lbcs="ics")
    assert older["cycles"][0]["skipped"] == {
        "aws": "aws has no files of 2020060100",
        "nomads": "nomads keeps only the last 10 days",
    }
    assert older["cycles"][0]["files"][0]["candidates"] == []


def test_a_relative_output_path_is_made_absolute(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert plan(output_path="stage")["output_path"] == str(tmp_path / "stage")
    home = os.path.expanduser("~")
    assert plan(output_path="~/stage")["output_path"] == os.path.join(home, "stage")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"colour": "red"}, "Unknown request keys: colour"),
        ({"source": "NAVGEM"}, "Unknown source 'NAVGEM'. Known sources: GFS"),
        ({"source": 7}, "Unknown source 7"),
        ({"grid": "0p10"}, "GFS has no grid '0p10'. Its grids: 0p25, 0p50, 1p00"),
        ({"ics_or_lbcs": None}, "needs ics_or_lbcs: 'ics', 'lbcs' or 'both'"),
        ({"ics_or_lbcs": "bcs"}, "ics_or_lbcs must be 'ics', 'lbcs' or 'both'"),
        ({"ics_or_lbcs": 1}, "ics_or_lbcs must be"),
        ({"time_offset_hours": -6}, "time_offset_hours must be a whole number"),
        ({"time_offset_hours": 1.5}, "time_offset_hours must be a whole number"),
        ({"forecast_length": True}, "forecast_length must be a whole number"),
        ({"forecast_length": 0}, "forecast_length must be a whole number"),
        ({"forecast_length": None}, "needs forecast_length"),
        ({"lbc_interval_hours": None}, "needs lbc_interval_hours"),
        ({"forecast_length": 15}, r"forecast_length \(15\) must be a whole number"),
        ({"output_path": None}, "needs output_path"),
        ({"output_path": " "}, "needs output_path"),
        ({"stores": []}, "stores must be a non-empty list"),
        ({"stores": "aws"}, "stores must be a non-empty list"),
        ({"stores": ["hpss"]}, "GFS has no store 'hpss'. Its stores: aws, nomads. A"),
        ({"stores": [1]}, "GFS has no store 1"),
        ({"stores": ["aws", "AWS"]}, "more than once"),
        ({"yyyymmddhh": "20240601"}, "yyyymmddhh: '20240601' is not a time"),
        ({"yyyymmddhh": True}, "yyyymmddhh: True is not a time"),
        ({"yyyymmddhh": "2024060109"}, "GFS runs at 00Z, 06Z, 12Z, 18Z, so it has no"),
        (
            {"time_offset_hours": 3},
            "no cycle at 2024060109 3 hours before 2024060112",
        ),
        ({"yyyymmddhh": "2024060518"}, "cycle 2024060518 has not run yet"),
        ({"yyyymmddhh": None}, "needs yyyymmddhh, the run's initialization time"),
        ({"first_cycle": "2024060100"}, "either yyyymmddhh or first_cycle"),
    ],
)
def test_a_request_that_is_wrong_is_refused(changes, message):
    with pytest.raises(ValueError, match=message):
        plan(**changes)


def test_a_request_must_be_a_dict():
    with pytest.raises(ValueError, match="must be a dict, got list"):
        _request.plan([], CATALOG, NOW)


@pytest.mark.parametrize(
    ("cycles", "message"),
    [
        ({"first_cycle": "2024060100"}, "also needs last_cycle, cycle_frequency_hours"),
        (
            {
                "first_cycle": "2024060112",
                "last_cycle": "2024060100",
                "cycle_frequency_hours": 12,
            },
            "last_cycle 2024060100 is before first_cycle 2024060112",
        ),
        (
            {
                "first_cycle": "2024060100",
                "last_cycle": "2024060118",
                "cycle_frequency_hours": 12,
            },
            "not a whole number of 12-hour steps",
        ),
        (
            {
                "first_cycle": "2024060100",
                "last_cycle": "2024060112",
                "cycle_frequency_hours": 0,
            },
            "cycle_frequency_hours must be a whole number",
        ),
        (
            {
                "first_cycle": "2021010100",
                "last_cycle": "2024060100",
                "cycle_frequency_hours": 6,
            },
            "more than the 1000 one request may have",
        ),
        (
            {
                "first_cycle": "2024060100",
                "last_cycle": "2024060100x",
                "cycle_frequency_hours": 6,
            },
            "last_cycle: '2024060100x'",
        ),
    ],
)
def test_a_range_of_cycles_that_is_wrong_is_refused(cycles, message):
    with pytest.raises(ValueError, match=message):
        plan(yyyymmddhh=None, **cycles)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        # 1 degree output is every 3 hours
        (
            {"grid": "1p00", "lbc_interval_hours": 1, "forecast_length": 12},
            "need GFS 1p00 forecast hours 1, 2, 4, 5, 7, 8, ..., but it has "
            "forecast hours every 3 hours",
        ),
        (
            {"grid": "1p00", "time_offset_hours": 390},
            "initial conditions of the 2024060112 run need GFS 1p00 forecast "
            "hours 390, but its forecasts end at hour 384",
        ),
        # 0.25 degree output is hourly, then every 3 hours
        (
            {"lbc_interval_hours": 1, "forecast_length": 124},
            "forecast hours 121, 122, 124, but it has forecast hours every 1 or 3",
        ),
        (
            {"forecast_length": 390},
            "forecast hours 390, but its forecasts end at hour 384",
        ),
    ],
)
def test_hours_the_grid_does_not_have_are_refused(changes, message):
    with pytest.raises(ValueError, match=message):
        plan(**changes)


def test_hrrr_and_rap_runs_from_any_hour():
    hrrr = plan(
        source="HRRR", yyyymmddhh="2024060113", forecast_length=18, lbc_interval_hours=3
    )
    assert hrrr["grid"] == "wrfprs"
    files = hrrr["cycles"][0]["files"]
    assert [f["forecast_hour"] for f in files] == [0, 3, 6, 9, 12, 15, 18]
    assert files[-1]["candidates"][0]["url"] == (
        "https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.20240601/conus/"
        "hrrr.t13z.wrfprsf18.grib2"
    )
    assert files[0]["path"] == "/stage/2024060113/ics/hrrr.t13z.wrfprsf00.grib2"
    # A 48 hour run from a cycle with longer forecasts
    long = plan(source="HRRR", yyyymmddhh="2024060118", forecast_length=48)
    assert long["cycles"][0]["files"][-1]["forecast_hour"] == 48
    # A RAP run at 12Z, from the 09Z cycle, which goes to hour 51
    rap = plan(
        source="RAP",
        grid="AWIP32",
        yyyymmddhh="2024060112",
        forecast_length=24,
        lbc_interval_hours=3,
        time_offset_hours=3,
    )
    (cycle,) = rap["cycles"]
    assert cycle["source_cycle"] == "2024060109"
    assert cycle["files"][-1]["name"] == "rap.t09z.awip32f27.grib2"
    assert cycle["files"][-1]["candidates"][0]["url"] == (
        "https://noaa-rap-pds.s3.amazonaws.com/rap.20240601/rap.t09z.awip32f27.grib2"
    )
    # NOMADS keeps two days of them
    assert cycle["skipped"] == {"nomads": "nomads keeps only the last 2 days"}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (
            {"source": "HRRR", "yyyymmddhh": "2024060113", "forecast_length": 24},
            "need HRRR wrfprs forecast hours 24, but its forecasts from 13Z end at "
            "hour 18, and those from 00, 06, 12, 18Z go to hour 48",
        ),
        (
            {"source": "RAP", "forecast_length": 24},
            "need RAP wrfnat forecast hours 24, but its forecasts from 12Z end at "
            "hour 21, and those from 03, 09, 15, 21Z go to hour 51",
        ),
        (
            {"source": "HRRR", "yyyymmddhh": "2024060112", "forecast_length": 54},
            "forecast hours 54, but its forecasts from 12Z end at hour 48. Choose",
        ),
    ],
)
def test_hours_a_cycle_does_not_have_are_refused(changes, message):
    with pytest.raises(ValueError, match=message):
        plan(**changes)


def test_a_cycle_hour_with_no_forecasts_is_refused():
    # A source with forecasts only from 00Z, which no catalog source is yet
    grid = {"hours": [{"cycles": [0], "hours": [0, 6]}]}
    with pytest.raises(
        ValueError, match="forecast hours 0, but it has no forecasts from 06Z"
    ):
        _request._check_hours("X", "g", grid, "ics", [0], 6, NOW)
