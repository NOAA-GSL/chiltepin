# SPDX-License-Identifier: Apache-2.0
"""Tests of the helpers that make initial and lateral boundary conditions."""

import datetime as dt
import json
from pathlib import Path

import pytest

from chiltepin.agents.mpas import _initial


def make_ungrib(
    root, times=("2024-06-01T12:00:00Z", "2024-06-01T18:00:00Z"), source="GFS"
):
    """Write an input data manifest, an ungrib record and its files, and return the record's path."""
    root = Path(root)
    run = root / "ungrib"
    run.mkdir(parents=True, exist_ok=True)
    manifest = root / "input_data.json"
    manifest.write_text(json.dumps({"source": source, "grid": "1p00"}))
    outputs = []
    for time in times:
        parsed = dt.datetime.strptime(time, "%Y-%m-%dT%H:%M:%SZ")
        path = run / f"FILE:{parsed.strftime('%Y-%m-%d_%H')}"
        path.write_text("intermediate")
        outputs.append({"path": str(path), "valid_time": time})
    record = run / "ungrib.json"
    record.write_text(
        json.dumps({"input_data": str(manifest), "step_hours": 6, "outputs": outputs})
    )
    return record


def test_an_ungrib_record_is_read(tmp_path):
    record = make_ungrib(tmp_path)
    ungrib = _initial.read_ungrib(str(record))
    assert ungrib["path"] == str(record)
    assert ungrib["md5"] == _initial.md5(str(record))
    assert ungrib["directory"] == str(tmp_path / "ungrib")
    assert ungrib["times"] == [dt.datetime(2024, 6, 1, 12), dt.datetime(2024, 6, 1, 18)]
    assert ungrib["paths"] == [
        str(tmp_path / "ungrib" / "FILE:2024-06-01_12"),
        str(tmp_path / "ungrib" / "FILE:2024-06-01_18"),
    ]
    assert ungrib["step_hours"] == 6


def test_a_record_that_cannot_be_read_is_refused(tmp_path):
    with pytest.raises(ValueError, match="There is no ungrib record at"):
        _initial.read_ungrib(str(tmp_path / "none.json"))
    bad = tmp_path / "bad.json"
    bad.write_text("{")
    with pytest.raises(ValueError, match="cannot be read"):
        _initial.read_ungrib(str(bad))
    (tmp_path / "dir.json").mkdir()
    with pytest.raises(ValueError, match="cannot be read"):
        _initial.read_ungrib(str(tmp_path / "dir.json"))


@pytest.mark.parametrize(
    "content",
    [
        [],
        {},
        {"outputs": [], "step_hours": 6, "input_data": "m"},
        {"outputs": [{"path": "p"}], "step_hours": 6, "input_data": "m"},
        {
            "outputs": [{"path": "p", "valid_time": "x"}],
            "step_hours": 6,
            "input_data": "m",
        },
        {
            "outputs": [{"path": "p", "valid_time": "2024-06-01T12:00:00Z"}],
            "step_hours": True,
            "input_data": "m",
        },
        {
            "outputs": [{"path": "p", "valid_time": "2024-06-01T12:00:00Z"}],
            "step_hours": 6.5,
            "input_data": "m",
        },
    ],
)
def test_a_record_of_something_else_is_refused(tmp_path, content):
    path = tmp_path / "ungrib.json"
    path.write_text(json.dumps(content))
    with pytest.raises(ValueError, match="is not a record of the WPS agent's ungrib"):
        _initial.read_ungrib(str(path))


def test_the_manifest_must_be_there_and_of_a_checked_source(tmp_path):
    record = make_ungrib(tmp_path)
    (tmp_path / "input_data.json").write_text("{}")
    with pytest.raises(ValueError, match="input data manifest .* cannot be read"):
        _initial.read_ungrib(str(record))
    (tmp_path / "input_data.json").unlink()
    with pytest.raises(ValueError, match="input data manifest .* cannot be read"):
        _initial.read_ungrib(str(record))
    for source in ("RAP", "HRRR"):
        record = make_ungrib(tmp_path, source=source)
        with pytest.raises(ValueError, match=f"for GFS data only, not {source}"):
            _initial.read_ungrib(str(record))


def test_the_intermediate_files_must_be_named_and_there(tmp_path):
    record = make_ungrib(tmp_path)
    content = json.loads(record.read_text())
    other = tmp_path / "elsewhere"
    other.mkdir()
    for outputs in (
        [{**content["outputs"][0], "path": str(tmp_path / "ungrib" / "other")}],
        [
            content["outputs"][0],
            {**content["outputs"][1], "path": str(other / "FILE:2024-06-01_18")},
        ],
    ):
        record.write_text(json.dumps({**content, "outputs": outputs}))
        with pytest.raises(ValueError, match="not named FILE:YYYY-MM-DD_HH in one dir"):
            _initial.read_ungrib(str(record))
    record.write_text(json.dumps(content))
    Path(content["outputs"][1]["path"]).unlink()
    with pytest.raises(
        ValueError, match=r"1 of the intermediate files .* are not there"
    ):
        _initial.read_ungrib(str(record))


def test_the_namelists():
    ics = _initial.ics_namelist("/m/box.graph.info")
    assert ics["nhyd_model"] == {"config_init_case": 7}
    assert ics["dimensions"]["config_nvertlevels"] == 55
    assert ics["preproc_stages"]["config_met_interp"] is True
    assert ics["preproc_stages"]["config_static_interp"] is False
    assert ics["decomposition"] == {
        "config_block_decomp_file_prefix": "/m/box.graph.info.part."
    }
    chosen = {
        **ics,
        "nhyd_model": {"config_init_case": 7, "config_theta_adv_order": 2},
        "dimensions": {"config_nvertlevels": 60},
        "data_sources": {"config_met_prefix": "FILE", "config_use_spechumd": True},
        "interpolation_control": {"config_extrap_airtemp": "constant"},
    }
    lbcs = _initial.lbcs_namelist(chosen, "/m/box.graph.info", 3)
    assert lbcs == {
        "nhyd_model": {"config_init_case": 9, "config_theta_adv_order": 2},
        "dimensions": {"config_nvertlevels": 60},
        "data_sources": {
            "config_met_prefix": "FILE",
            "config_use_spechumd": True,
            "config_fg_interval": 10800,
        },
        "interpolation_control": {"config_extrap_airtemp": "constant"},
        "decomposition": {"config_block_decomp_file_prefix": "/m/box.graph.info.part."},
    }
    # The initial conditions' options are not changed
    assert "config_fg_interval" not in chosen["data_sources"]
    assert chosen["nhyd_model"]["config_init_case"] == 7
    plain = _initial.lbcs_namelist({"data_sources": {}}, "/m/g", 6)
    assert plain["nhyd_model"] == {"config_init_case": 9}
    assert "preproc_stages" not in lbcs


def test_the_boundary_conditions_and_streams():
    ungrib = {"step_hours": 3, "directory": "/u"}
    assert _initial.boundary(ungrib, 6) == {
        "interval_hours": 3,
        "length": 6,
        "offset": 0,
        "path": "/u",
    }
    ics = _initial.ics_streams("/m/box.static.nc")
    assert ics["input"]["filename_template"] == "/m/box.static.nc"
    assert ics["output"]["filename_template"] == "init.nc"
    lbcs = _initial.lbcs_streams("/r/init.nc", 3)
    assert lbcs["input"]["filename_template"] == "/r/init.nc"
    assert lbcs["lbc"]["output_interval"] == "3:00:00"
    assert lbcs["lbc"]["filename_template"] == "lbc.$Y-$M-$D_$h.$m.$s.nc"
    assert _initial.lbc_names(
        [dt.datetime(2024, 6, 1, 12), dt.datetime(2024, 6, 2, 0)]
    ) == [
        "lbc.2024-06-01_12.00.00.nc",
        "lbc.2024-06-02_00.00.00.nc",
    ]
