# SPDX-License-Identifier: Apache-2.0
"""Tests of the helpers that run MPAS-Atmosphere's model."""

import datetime as dt

import pytest
from netCDF4 import Dataset

from chiltepin.agents.mpas import _forecast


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
    # With the variables MPASSIT and UPP read besides MPAS's lists
    assert streams["output"]["vars"] == list(_forecast.HISTORY_EXTRA)
    assert streams["output"]["vars"][:3] == ["zs", "dzs", "ter"]
    assert {"znt", "ust", "isltyp", "qke"} <= set(streams["output"]["vars"])
    assert streams["diagnostics"]["vars"] == list(_forecast.DIAGNOSTICS_EXTRA)
    assert {"rainncv", "refl10cm", "swdnb"} <= set(streams["diagnostics"]["vars"])
    # Not the ones MPAS's streams write already
    assert not {"hfx", "lh", "hpbl"} & set(streams["output"]["vars"])
    assert streams["diagnostics"]["output_interval"] == "1:00:00"
    assert streams["diagnostics"]["filename_template"] == "diag.$Y-$M-$D_$h.$m.$s.nc"
    everything = _forecast.streams("/r/init.nc", 6, 1, 6, "/m/u.nc", "/g/tau.nc")
    assert everything["lbc_in"]["input_interval"] == "6:00:00"
    assert everything["ugwp_oro_data_in"]["filename_template"] == "/m/u.nc"
    assert everything["ugwp_ngw_in"]["filename_template"] == "/g/tau.nc"
