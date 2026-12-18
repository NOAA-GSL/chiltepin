# SPDX-License-Identifier: Apache-2.0
"""Tests of the helpers that run MPAS-Atmosphere's model."""

import datetime as dt

import pytest
from netCDF4 import Dataset

from chiltepin.agents.mpas import _forecast, _variables
from tests.test_mpas_variables import write_registry, write_stream_lists


def write_init(path, spacing=10000.0, boundary=(0, 1, 7), spacing_variable=True):
    """Write an init.nc with the variables the forecast reads, and return its path."""
    with Dataset(path, "w") as data:
        data.createDimension("nCells", len(boundary) if boundary else 1)
        if spacing_variable:
            data.createDimension("Time", None)
            data.createVariable("nominalMinDc", "f8", ("Time",))[0] = spacing
        if boundary is not None:
            data.createVariable("bdyMaskCell", "i4", ("nCells",))[:] = boundary
    return str(path)


def test_the_mesh_of_initial_conditions(tmp_path):
    regional = _forecast.mesh_of(write_init(tmp_path / "r.nc", 3000.0))
    assert regional == {"spacing_m": 3000.0, "regional": True}
    world = _forecast.mesh_of(write_init(tmp_path / "g.nc", boundary=(0, 0, 0)))
    assert world == {"spacing_m": 10000.0, "regional": False}
    # A mesh with no boundary mask is a global one
    assert not _forecast.mesh_of(write_init(tmp_path / "n.nc", boundary=None))[
        "regional"
    ]


def test_a_file_without_the_spacing_is_refused(tmp_path):
    with pytest.raises(ValueError, match="mesh spacing of .* cannot be read"):
        _forecast.mesh_of(write_init(tmp_path / "x.nc", spacing_variable=False))
    with pytest.raises(ValueError, match="cannot be read"):
        _forecast.mesh_of(str(tmp_path / "none.nc"))


@pytest.mark.parametrize(
    ("spacing", "step"),
    [
        (120000.0, 720),
        (50000.0, 300),
        (10000.0, 60),
        # A spacing a little under the nominal one, as nominalMinDc is
        (9986.44, 60),
        (49900.0, 300),
        (3000.0, 18),
        (12000.0, 72),
        (100.0, 1),
    ],
)
def test_the_default_time_step_is_stable_and_divides_an_hour(spacing, step):
    assert _forecast.safe_step(spacing) == step
    assert 3600 % step == 0


def test_a_requested_time_step_is_checked(tmp_path):
    assert _forecast.check_step(60, 10000.0) == 60
    assert _forecast.check_step(30, 10000.0) == 30
    for bad in (0, -60, 7, 61.0, 60.0, "60", True, None):
        with pytest.raises(
            ValueError, match="whole number of seconds that divides 3600"
        ):
            _forecast.check_step(bad, 10000.0)
    with pytest.raises(
        ValueError, match=r"120 s is not stable .* 10 km, .* at most 61 s"
    ):
        _forecast.check_step(120, 10000.0)
    assert _forecast.check_step(60, 9986.44) == 60
    # More than 1% over is refused
    with pytest.raises(ValueError, match="is not stable"):
        _forecast.check_step(60, 9800.0)


def test_the_output_files():
    start = dt.datetime(2024, 6, 1, 12)
    times = _forecast.output_times(start, 6, 3)
    assert times == [start, dt.datetime(2024, 6, 1, 15), dt.datetime(2024, 6, 1, 18)]
    # A length that is not a multiple of the interval ends at the last one before it
    assert len(_forecast.output_times(start, 4, 3)) == 2
    assert _forecast.output_names("history", times[:1]) == [
        "history.2024-06-01_12.00.00.nc"
    ]


def test_the_tables_are_linked_but_not_what_uwtools_writes(tmp_path):
    for name in (
        "namelist.atmosphere",
        "streams.atmosphere",
        "VEGPARM.TBL",
        "stream_list.atmosphere.output",
    ):
        (tmp_path / name).write_text("")
    assert _forecast.tables(str(tmp_path)) == {
        "VEGPARM.TBL": str(tmp_path / "VEGPARM.TBL"),
        "stream_list.atmosphere.output": str(
            tmp_path / "stream_list.atmosphere.output"
        ),
    }


def test_the_ugwp_files_follow_the_options():
    assert _forecast.ugwp({}) == {"orography": False, "non_stationary": False}
    assert _forecast.ugwp(
        {"physics": {"config_gwdo_scheme": "bl_ugwp_gwdo", "config_ngw_scheme": True}}
    ) == {"orography": True, "non_stationary": True}
    assert (
        _forecast.ugwp({"physics": {"config_gwdo_scheme": "bl_ysu_gwdo"}})["orography"]
        is False
    )


def test_the_streams():
    streams = _forecast.streams("/r/init.nc", 3, 1, None, None, None)
    assert set(streams) == {"input", "output", "diagnostics"}
    assert streams["input"]["filename_template"] == "/r/init.nc"
    assert streams["output"]["output_interval"] == "3:00:00"
    assert streams["output"]["filename_template"] == "history.$Y-$M-$D_$h.$m.$s.nc"
    assert streams["output"]["files"] == ["stream_list.atmosphere.output"]
    # With only MPAS's lists, unless told of more for the history stream
    assert "vars" not in streams["output"] and "vars" not in streams["diagnostics"]
    more = _forecast.streams("/r/init.nc", 3, 1, None, None, None, ["zs", "znt"])
    assert more["output"]["vars"] == ["zs", "znt"]
    assert "vars" not in more["diagnostics"]
    # None is the same as none to add
    empty = _forecast.streams("/r/init.nc", 3, 1, None, None, None, [])
    assert "vars" not in empty["output"]
    assert streams["diagnostics"]["output_interval"] == "1:00:00"
    assert streams["diagnostics"]["filename_template"] == "diag.$Y-$M-$D_$h.$m.$s.nc"
    everything = _forecast.streams("/r/init.nc", 6, 1, 6, "/m/u.nc", "/g/tau.nc")
    assert everything["lbc_in"]["input_interval"] == "6:00:00"
    assert everything["ugwp_oro_data_in"]["filename_template"] == "/m/u.nc"
    assert everything["ugwp_ngw_in"]["filename_template"] == "/g/tau.nc"


def test_the_variables_to_write_come_from_the_install(tmp_path, monkeypatch):
    registry = _variables.read_registry(write_registry(tmp_path))
    share = write_stream_lists(tmp_path / "share")
    monkeypatch.setattr(
        _variables,
        "PROFILE",
        {
            "HFX": "hfx",
            "ZNT": "znt",
            "QKE": "qke",
            "QNCLOUD": "nc",
            "FORK": "forkonly",
            "RAINNCV": "rainncv",
            "GLW": "glw",
        },
    )
    # What the install's Registry has and neither default stream writes: not hfx,
    # or nc, in the scalars, which the history stream writes, or rainncv, which
    # the diagnostics stream writes
    assert _forecast.stream_variables(str(share), registry) == [
        "zs",
        "dzs",
        "ter",
        "znt",
        "qke",
        "glw",
    ]
    # And what the profile asks for, before the install is read, for a run's record
    assert _forecast.requested_variables() == [
        "zs",
        "dzs",
        "ter",
        "hfx",
        "znt",
        "qke",
        "nc",
        "forkonly",
        "rainncv",
        "glw",
    ]


# Physics


@pytest.mark.parametrize("suite", ["mesoscale_reference", "convection_permitting"])
def test_a_physics_suite_is_one_mpas_has(suite):
    assert _forecast.check_suite(suite) == suite


@pytest.mark.parametrize("suite", ["none", "hrrrv5", "", None, 1])
def test_other_physics_suites_are_refused(suite):
    with pytest.raises(ValueError, match="physics_suite must be one of"):
        _forecast.check_suite(suite)


@pytest.mark.parametrize(
    ("physics", "thompson"),
    [
        ({"config_physics_suite": "mesoscale_reference"}, False),
        ({"config_physics_suite": "convection_permitting"}, True),
        # A scheme the namelist sets wins over its suite's
        (
            {
                "config_physics_suite": "mesoscale_reference",
                "config_microp_scheme": "mp_thompson_aerosols",
            },
            True,
        ),
        (
            {
                "config_physics_suite": "convection_permitting",
                "config_microp_scheme": "mp_wsm6",
            },
            False,
        ),
        ({"config_microp_scheme": "suite"}, False),
        ({}, False),
    ],
)
def test_a_forecast_uses_thompson_by_its_suite_or_its_scheme(physics, thompson):
    assert _forecast.uses_thompson({"physics": physics}) is thompson


def test_an_install_has_the_thompson_tables_if_each_has_data(tmp_path):
    assert not _forecast.has_thompson_tables(str(tmp_path))
    for name in _forecast.THOMPSON_TABLES:
        (tmp_path / name).write_bytes(b"table")
    assert _forecast.has_thompson_tables(str(tmp_path))
    (tmp_path / _forecast.THOMPSON_TABLES[0]).write_bytes(b"")
    assert not _forecast.has_thompson_tables(str(tmp_path))
