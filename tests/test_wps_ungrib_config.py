# SPDX-License-Identifier: Apache-2.0
"""Tests of making a run of ungrib from an input data manifest."""

import datetime as dt
import json

import pytest

from chiltepin.agents.wps import _ungrib as U


def entry(hour, role="lbcs", name=None, **extra):
    valid = dt.datetime(2024, 6, 1, 12) + dt.timedelta(hours=hour)
    return {
        "role": role,
        "forecast_hour": hour,
        "valid_time": valid.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "name": name or f"gfs.f{hour:03d}",
        "path": f"/stage/2024060112/{role}/gfs.f{hour:03d}",
        "status": "downloaded",
        "size": 100 + hour,
        "md5": f"m{hour}",
        **extra,
    }


def manifest(*entries, **extra):
    return {
        "source": "GFS",
        "grid": "1p00",
        "cycle": "2024060112",
        "complete": True,
        "files": list(entries),
        **extra,
    }


def write(tmp_path, data):
    path = tmp_path / "input_data.json"
    path.write_text(json.dumps(data))
    return str(path)


def test_a_manifest_s_files_by_valid_time(tmp_path):
    # Listed out of order, as a manifest merged from two requests may be
    path = write(tmp_path, manifest(entry(12), entry(0, "ics"), entry(6)))
    read = U.read_input(path)
    assert [e["forecast_hour"] for e in read["files"]] == [0, 6, 12]
    assert read["paths"] == [
        "/stage/2024060112/ics/gfs.f000",
        "/stage/2024060112/lbcs/gfs.f006",
        "/stage/2024060112/lbcs/gfs.f012",
    ]
    assert read["times"] == [
        dt.datetime(2024, 6, 1, 12),
        dt.datetime(2024, 6, 1, 18),
        dt.datetime(2024, 6, 2, 0),
    ]
    assert read["source"] == "GFS"


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ([], "it lists no files"),
        (manifest(), "it lists no files"),
        (manifest("gfs.f000"), "a file is not one"),
        ({**manifest(entry(0)), "source": None}, "it has no source"),
        ({k: v for k, v in manifest(entry(0)).items() if k != "grid"}, "has no grid"),
        (manifest(entry(0), entry(6, status="failed")), "not all staged: gfs.f006"),
        (manifest(entry(0), complete=False), "not all staged: it is incomplete"),
        (manifest({"path": "/x", "status": "reused"}), "has no valid_time or path"),
        (manifest(entry(0, valid_time="June 1")), "has no valid_time or path"),
        (manifest(entry(0), entry(0, "ics")), "two files of one valid time"),
        (manifest(entry(0), cycle="2024-06-01"), "its cycle, '2024-06-01', is not"),
    ],
)
def test_a_manifest_that_cannot_be_ungribbed_is_refused(tmp_path, data, message):
    with pytest.raises(ValueError, match=message):
        U.read_input(write(tmp_path, data))


def test_a_manifest_that_is_not_there_or_not_json(tmp_path):
    with pytest.raises(ValueError, match="There is no input data manifest at"):
        U.read_input(str(tmp_path / "none.json"))
    (tmp_path / "bad.json").write_text("{not json")
    with pytest.raises(ValueError, match="cannot be read"):
        U.read_input(str(tmp_path / "bad.json"))


@pytest.mark.parametrize(
    ("name", "copy"),
    [
        ("Vtable.mine", "Vtable.mine"),
        ("Vtable.GFS", "Vtable.GFS"),
        ("my_table", "Vtable.my_table"),
        ("namelist.wps", "Vtable.namelist.wps"),
        ("Vtable", "Vtable.custom"),
        ("Vtable.", "Vtable.custom"),
    ],
)
def test_a_vtable_of_your_own_is_copied_by_its_name_or_with_vtable_first(name, copy):
    assert U.vtable_copy_name(name) == copy


def test_the_interval_is_whole_hours_and_even():
    hour = dt.timedelta(hours=1)
    start = dt.datetime(2024, 6, 1, 12)
    assert U.interval_hours([start]) == 1
    assert U.interval_hours([start, start + 6 * hour, start + 12 * hour]) == 6
    with pytest.raises(ValueError, match="evenly spaced in time, but these are"):
        U.interval_hours([start, start + 3 * hour, start + 9 * hour])
    with pytest.raises(ValueError, match="whole hours apart"):
        U.interval_hours([start, start + dt.timedelta(minutes=90)])


def test_each_source_s_grid_has_its_wps_vtable():
    assert U.vtable_name("GFS", "0p25") == "Vtable.GFS"
    assert U.vtable_name("RAP", "wrfnat") == "Vtable.raphrrr"
    assert U.vtable_name("HRRR", "wrfprs") == "Vtable.RAP.pressure.ncep"
    assert U.vtable_name("GFS", "2p50") is None
    # Every grid of the input data agent's catalog has one
    from chiltepin.agents.data import _catalog

    for source, spec in _catalog.load().items():
        for grid in spec["grids"]:
            assert U.vtable_name(source, grid), (source, grid)


def test_uwtools_configuration_of_a_manifest(tmp_path):
    read = U.read_input(write(tmp_path, manifest(entry(0, "ics"), entry(6))))
    config = U.config_of(read, "/run", "/wps/Vtable.GFS", "/wps/bin/ungrib.exe")
    assert config == {
        "ungrib": {
            "execution": {"executable": "/wps/bin/ungrib.exe"},
            "gribfiles": [
                "/stage/2024060112/ics/gfs.f000",
                "/stage/2024060112/lbcs/gfs.f006",
            ],
            "rundir": "/run",
            "start": "2024-06-01T12:00:00",
            "stop": "2024-06-01T18:00:00",
            "step": 6,
            "vtable": "/wps/Vtable.GFS",
        }
    }
    # uwtools reads a number of hours
    from uwtools.utils.time import to_timedelta

    assert to_timedelta(config["ungrib"]["step"]) == dt.timedelta(hours=6)


def test_the_intermediate_files_of_the_times():
    times = [dt.datetime(2024, 6, 1, 12), dt.datetime(2024, 6, 1, 18)]
    assert U.outputs("/run", times) == [
        "/run/FILE:2024-06-01_12",
        "/run/FILE:2024-06-01_18",
    ]


def test_the_end_of_a_log(tmp_path):
    log = tmp_path / "ungrib.log"
    log.write_text("x" * 100 + "the end")
    assert U.tail(str(log), limit=7) == "the end"
    assert U.tail(str(tmp_path / "none.log")) == ""
