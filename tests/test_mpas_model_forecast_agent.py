# SPDX-License-Identifier: Apache-2.0
"""Tests of the MPAS model agent's forecasts, with the task stood in."""

import asyncio
import json
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from parsl.app.errors import BashExitFailure

from chiltepin.agents.mpas import _forecast, _variables
from chiltepin.agents.mpas.model import _ModelBehavior
from tests.test_mpas_forecast import write_init
from tests.test_mpas_variables import REGISTRY_XML, write_stream_lists


def done_future(result=None, error=None):
    future = Future()
    if error is None:
        future.set_result(result)
    else:
        future.set_exception(error)
    return future


@pytest.fixture
def behavior(monkeypatch):
    monkeypatch.setattr(
        _ModelBehavior,
        "_configured_resources",
        staticmethod(lambda: {"service", "compute", "mpi"}),
    )
    return _ModelBehavior()


@pytest.fixture
def mpas(tmp_path):
    """Return an MPAS install's programs, with its share directory."""
    prefix = tmp_path / "mpas" / "8.4.2"
    share = prefix / "share" / "MPAS" / "core_atmosphere"
    share.mkdir(parents=True)
    for name in ("namelist.atmosphere", "streams.atmosphere", "VEGPARM.TBL"):
        (share / name).write_text("")
    # What the install keeps of its Registry, and its default streams' lists
    (prefix / _variables.REGISTRY).parent.mkdir(parents=True, exist_ok=True)
    (prefix / _variables.REGISTRY).write_text(REGISTRY_XML)
    write_stream_lists(share)
    return {
        "prefix": str(prefix),
        "init_atmosphere": str(prefix / "bin" / "mpas_init_atmosphere"),
        "atmosphere": str(prefix / "bin" / "mpas_atmosphere"),
    }


def make_conditions(root, regional=True, lbc_times=("12", "18"), spacing=10000.0):
    """Make what make_ics and make_lbcs leave, and return their run directories."""
    root = Path(root)
    mesh = root / "meshes" / "box"
    mesh.mkdir(parents=True, exist_ok=True)
    (mesh / "box.static.nc").write_bytes(b"static")
    (mesh / "box.graph.info.part.4").write_text("part")
    ics = root / "run" / "make_ics"
    ics.mkdir(parents=True, exist_ok=True)
    init = ics / "init.nc"
    write_init(init, spacing, boundary=(0, 1, 7) if regional else (0, 0, 0))
    (ics / "ics.json").write_text(
        json.dumps(
            {
                "step": "ics",
                "mpas_version": "8.4.2",
                "static": str(mesh / "box.static.nc"),
                "init": str(init),
                "start": "2024-06-01T12:00:00",
            }
        )
    )
    if not regional:
        return ics, None
    from chiltepin.agents.mpas import _static

    lbcs = root / "run" / "make_lbcs"
    lbcs.mkdir(parents=True, exist_ok=True)
    files = [lbcs / f"lbc.2024-06-01_{hour}.00.00.nc" for hour in lbc_times]
    for file in files:
        file.write_text("lbc")
    (lbcs / "lbcs.json").write_text(
        json.dumps(
            {
                "step": "lbcs",
                "ics": str(ics),
                "ics_md5": _static.md5(str(ics / "ics.json")),
                "step_hours": 6,
                "lbcs": [str(file) for file in files],
            }
        )
    )
    return ics, lbcs


@pytest.fixture
def conditions(tmp_path):
    return make_conditions(tmp_path)


@pytest.fixture
def forecast_request(conditions, tmp_path):
    ics, lbcs = conditions

    def build(**changes):
        request = {
            "ics": str(ics),
            "lbcs": str(lbcs),
            "mpas_dir": str(tmp_path / "mpas"),
            "run_dir": str(tmp_path / "run" / "forecast"),
            "length_hours": 6,
            **changes,
        }
        return {key: value for key, value in request.items() if value is not None}

    return build


def stand_in(monkeypatch, behavior, mpas, answer=None, error=None):
    """Replace the installs and the task, which makes the files the record lists."""
    seen = {"task": []}
    monkeypatch.setattr(behavior, "install_mpas", AsyncMock(return_value=mpas))
    monkeypatch.setattr(behavior, "install_geog", AsyncMock(return_value={}))

    def task(config, run_dir, record, **kwargs):
        seen["task"].append((config, run_dir, record, kwargs))
        if error is None and answer is None:
            run = Path(run_dir)
            run.mkdir(parents=True, exist_ok=True)
            for name in record["history"] + record["diagnostics"]:
                Path(name).write_text("output")
            (run / "forecast.json").write_text(json.dumps(record))
        return done_future(result=answer or record, error=error)

    monkeypatch.setattr(behavior, "_run_mpas", Mock(side_effect=task))
    seen["mpas"] = behavior.install_mpas
    seen["geog"] = behavior.install_geog
    return seen


def without_stream_lists(links):
    """Drop the stream lists, which the install's share directory also supplies."""
    return {k: v for k, v in links.items() if not k.startswith("stream_list.")}


async def test_a_regional_forecast_runs_on_mpi(
    monkeypatch, behavior, mpas, conditions, forecast_request, tmp_path
):
    seen = stand_in(monkeypatch, behavior, mpas)
    ics, lbcs = conditions
    result = await behavior.forecast(forecast_request())
    run = tmp_path / "run" / "forecast"
    assert result == {
        "history": [
            str(run / "history.2024-06-01_12.00.00.nc"),
            str(run / "history.2024-06-01_18.00.00.nc"),
        ],
        "diagnostics": [
            str(run / f"diag.2024-06-01_{hour}.00.00.nc") for hour in range(12, 19)
        ],
        "run_dir": str(run),
        "record": str(run / "forecast.json"),
        "reused": False,
    }
    seen["mpas"].assert_awaited_once_with(str(tmp_path / "mpas"))
    seen["geog"].assert_not_awaited()
    ((config, run_dir, record, kwargs),) = seen["task"]
    assert run_dir == str(run)
    assert kwargs["executor"] == ["mpi"]
    assert kwargs["chiltepin_task_geometry"]["num_ranks"] == 1
    model = config["mpas"]
    share = Path(mpas["prefix"]) / "share" / "MPAS" / "core_atmosphere"
    assert model["domain"] == "regional"
    assert model["length"] == 6
    assert model["execution"] == {
        "executable": mpas["atmosphere"],
        "mpicmd": "$PARSL_MPI_PREFIX",
    }
    assert model["namelist"]["base_file"] == str(share / "namelist.atmosphere")
    namelist = model["namelist"]["update_values"]
    # 6 s per km of the mesh's 10 km
    assert namelist["nhyd_model"] == {"config_dt": 60.0}
    assert namelist["limited_area"] == {"config_apply_lbcs": True}
    assert namelist["decomposition"] == {
        "config_block_decomp_file_prefix": str(
            tmp_path / "meshes" / "box" / "box.graph.info.part."
        )
    }
    assert model["lateral_boundary_conditions"] == {
        "interval_hours": 6,
        "offset": 0,
        "path": str(lbcs),
    }
    # The tables, and every boundary file
    assert without_stream_lists(model["files_to_link"]) == {
        "VEGPARM.TBL": str(share / "VEGPARM.TBL"),
        "lbc.2024-06-01_12.00.00.nc": str(lbcs / "lbc.2024-06-01_12.00.00.nc"),
        "lbc.2024-06-01_18.00.00.nc": str(lbcs / "lbc.2024-06-01_18.00.00.nc"),
    }
    streams = model["streams"]
    assert set(streams) == {"input", "output", "diagnostics", "lbc_in"}
    assert streams["input"]["filename_template"] == str(ics / "init.nc")
    assert streams["output"]["output_interval"] == "6:00:00"
    assert streams["diagnostics"]["output_interval"] == "1:00:00"
    assert streams["lbc_in"]["input_interval"] == "6:00:00"
    assert record["step"] == "forecast"
    assert record["time_step"] == 60
    assert record["start"] == "2024-06-01T12:00:00"
    assert record["lbcs"] == str(lbcs)
    assert len(record["ics_md5"]) == len(record["lbcs_md5"]) == 32
    assert record["namelist"] == namelist
    # What the profile asks for, and of it what this install has that its default
    # streams do not write: not hfx, which they do, or nc, which their scalars hold
    assert record["stream_vars"] == _forecast.requested_variables()
    # and glw and sr, which the profile has for UPP and the Registry here has
    assert streams["output"]["vars"] == [
        "zs",
        "dzs",
        "ter",
        "znt",
        "isltyp",
        "qke",
        "glw",
        "sr",
    ]
    assert "vars" not in streams["diagnostics"]


async def test_a_run_made_with_other_stream_variables_is_not_reused(
    monkeypatch, behavior, mpas, forecast_request
):
    seen = stand_in(monkeypatch, behavior, mpas)
    await behavior.forecast(forecast_request())
    assert (await behavior.forecast(forecast_request()))["reused"] is True
    monkeypatch.setattr(_variables, "PROFILE", {**_variables.PROFILE, "NEW": "newvar"})
    assert (await behavior.forecast(forecast_request()))["reused"] is False
    assert len(seen["task"]) == 2


async def test_the_request_sets_the_intervals_step_and_ranks(
    monkeypatch, behavior, mpas, forecast_request
):
    seen = stand_in(monkeypatch, behavior, mpas)
    result = await behavior.forecast(
        forecast_request(
            length_hours=4,
            history_interval_hours=1,
            diagnostics_interval_hours=2,
            time_step=30,
            ranks=4,
        )
    )
    assert len(result["history"]) == 5 and len(result["diagnostics"]) == 3
    ((config, _, record, kwargs),) = seen["task"]
    assert config["mpas"]["streams"]["output"]["output_interval"] == "1:00:00"
    assert config["mpas"]["streams"]["diagnostics"]["output_interval"] == "2:00:00"
    assert config["mpas"]["namelist"]["update_values"]["nhyd_model"] == {
        "config_dt": 30.0
    }
    assert kwargs["chiltepin_task_geometry"]["num_ranks"] == 4
    assert record["history_interval_hours"] == 1


async def test_a_global_forecast_reads_no_boundary_conditions(
    monkeypatch, behavior, mpas, tmp_path
):
    seen = stand_in(monkeypatch, behavior, mpas)
    ics, _ = make_conditions(tmp_path / "globe", regional=False, spacing=120000.0)
    request = {
        "ics": str(ics),
        "mpas_dir": str(tmp_path / "mpas"),
        "run_dir": str(tmp_path / "forecast"),
        "length_hours": 24,
    }
    await behavior.forecast(request)
    ((config, _, record, _),) = seen["task"]
    assert config["mpas"]["domain"] == "global"
    assert "lateral_boundary_conditions" not in config["mpas"]
    assert "lbc_in" not in config["mpas"]["streams"]
    assert without_stream_lists(config["mpas"]["files_to_link"]) == {
        "VEGPARM.TBL": str(
            Path(mpas["prefix"]) / "share" / "MPAS" / "core_atmosphere" / "VEGPARM.TBL"
        )
    }
    update = config["mpas"]["namelist"]["update_values"]
    assert update["limited_area"] == {"config_apply_lbcs": False}
    assert update["nhyd_model"] == {"config_dt": 720.0}
    assert record["lbcs"] is None and record["lbcs_md5"] is None
    with pytest.raises(ValueError, match="is global, so the forecast reads no lbcs"):
        await behavior.forecast({**request, "lbcs": str(tmp_path)})


async def test_the_ugwp_options_read_their_files(
    monkeypatch, behavior, mpas, forecast_request, tmp_path
):
    seen = stand_in(monkeypatch, behavior, mpas)
    namelist = {
        "physics": {"config_gwdo_scheme": "bl_ugwp_gwdo", "config_ngw_scheme": True}
    }
    orography = tmp_path / "meshes" / "box" / "box.ugwp_oro_data.nc"
    long = tmp_path / ("g" * 200) / ("e" * 200)
    with pytest.raises(ValueError, match="UGWP orographic drag reads .*make_static"):
        await behavior.forecast(forecast_request(namelist=namelist))
    orography.write_text("ugwp")
    with pytest.raises(ValueError, match="geog_dir must be a non-empty path"):
        await behavior.forecast(forecast_request(namelist=namelist))
    # The table's path is read by MPAS, so it is checked
    with pytest.raises(ValueError, match="A path is too long for MPAS"):
        await behavior.forecast(forecast_request(namelist=namelist, geog_dir=str(long)))
    geog = tmp_path / "geog"
    await behavior.forecast(forecast_request(namelist=namelist, geog_dir=str(geog)))
    seen["geog"].assert_awaited_once_with(str(geog), ["ugwp_limb_tau"])
    ((config, _, record, _),) = seen["task"]
    streams = config["mpas"]["streams"]
    assert streams["ugwp_oro_data_in"]["filename_template"] == str(orography)
    assert streams["ugwp_ngw_in"]["filename_template"] == str(geog / "ugwp_limb_tau.nc")
    assert record["ugwp_oro_data"] == str(orography)
    assert record["geog_dir"] == str(geog)
    # The orographic drag alone needs no GEOG data
    await behavior.forecast(
        forecast_request(
            run_dir=str(tmp_path / "other"),
            namelist={"physics": {"config_gwdo_scheme": "bl_ugwp_gwdo"}},
        )
    )
    assert "ugwp_ngw_in" not in seen["task"][1][0]["mpas"]["streams"]
    assert seen["geog"].await_count == 1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"ics": None}, "ics must be a non-empty path"),
        ({"mpas_dir": ""}, "mpas_dir must be a non-empty path"),
        ({"run_dir": 3}, "run_dir must be a non-empty path"),
        ({"length_hours": None}, "length_hours must be a positive whole number"),
        ({"length_hours": 0}, "length_hours must be a positive whole number"),
        ({"length_hours": 1.5}, "length_hours must be a positive whole number"),
        ({"history_interval_hours": True}, "history_interval_hours must be a positive"),
        ({"diagnostics_interval_hours": -1}, "diagnostics_interval_hours must be"),
        ({"time_step": 7}, "divides 3600"),
        ({"time_step": 120}, "120 s is not stable"),
        ({"ranks": 3}, "3 ranks need the mesh's partition"),
        ({"namelist": []}, "namelist must be"),
        ({"extra": 1}, "Unknown request keys: extra"),
        (
            {"namelist": {"nhyd_model": {"config_dt": 1.0}}},
            "nhyd_model.config_dt is set by the agent",
        ),
        (
            {"namelist": {"limited_area": {"config_apply_lbcs": False}}},
            "limited_area.config_apply_lbcs is set by the agent",
        ),
        ({"lbcs": None}, "is regional, so the forecast needs lbcs"),
        ({"length_hours": 7}, "reach 6 hours, not the 7 of the forecast"),
    ],
)
async def test_an_invalid_request_is_refused_before_any_work(
    monkeypatch, behavior, mpas, forecast_request, change, message
):
    seen = stand_in(monkeypatch, behavior, mpas)
    with pytest.raises(ValueError, match=message):
        await behavior.forecast(forecast_request(**change))
    seen["mpas"].assert_not_awaited()
    assert seen["task"] == []


async def test_the_conditions_must_be_there_and_fit(
    monkeypatch, behavior, mpas, conditions, forecast_request, tmp_path
):
    stand_in(monkeypatch, behavior, mpas)
    ics, lbcs = conditions
    with pytest.raises(ValueError, match="has no run of make_ics"):
        await behavior.forecast(forecast_request(ics=str(tmp_path)))
    with pytest.raises(ValueError, match="has no run of make_lbcs"):
        await behavior.forecast(forecast_request(lbcs=str(tmp_path)))
    (lbcs / "lbc.2024-06-01_18.00.00.nc").unlink()
    with pytest.raises(ValueError, match="boundary conditions in .* are missing"):
        await behavior.forecast(forecast_request())
    # Boundary conditions of other initial conditions
    other, _ = make_conditions(tmp_path / "other")
    with pytest.raises(ValueError, match="were not made from the initial conditions"):
        await behavior.forecast(forecast_request(ics=str(other)))
    (ics / "init.nc").unlink()
    with pytest.raises(ValueError, match="initial conditions in .* are missing"):
        await behavior.forecast(forecast_request())


async def test_a_forecast_shorter_than_the_boundary_conditions_runs(
    monkeypatch, behavior, mpas, forecast_request
):
    seen = stand_in(monkeypatch, behavior, mpas)
    result = await behavior.forecast(forecast_request(length_hours=4))
    assert [Path(name).name for name in result["history"]] == [
        "history.2024-06-01_12.00.00.nc"
    ]
    # The boundary file after the end is linked, as the model reads it
    assert "lbc.2024-06-01_18.00.00.nc" in seen["task"][0][0]["mpas"]["files_to_link"]


async def test_the_same_request_reuses_the_run(
    monkeypatch, behavior, mpas, forecast_request, tmp_path
):
    seen = stand_in(monkeypatch, behavior, mpas)
    first = await behavior.forecast(forecast_request())
    again = await behavior.forecast(forecast_request())
    assert first["reused"] is False and again["reused"] is True
    assert {**again, "reused": False} == first
    assert len(seen["task"]) == 1
    await behavior.forecast(forecast_request(), overwrite=True)
    assert len(seen["task"]) == 2
    await behavior.forecast(forecast_request(history_interval_hours=3))
    assert len(seen["task"]) == 3
    # A missing file makes it run again
    Path(first["diagnostics"][-1]).unlink()
    await behavior.forecast(forecast_request(history_interval_hours=3))
    assert len(seen["task"]) == 4
    # A run_dir that is not a forecast is not replaced
    other = tmp_path / "mine"
    other.mkdir()
    (other / "file").write_text("x")
    with pytest.raises(FileExistsError, match="not a run of this step"):
        await behavior.forecast(forecast_request(run_dir=str(other)))


async def test_requests_for_one_run_wait_for_each_other(
    monkeypatch, behavior, mpas, forecast_request
):
    seen = stand_in(monkeypatch, behavior, mpas)
    results = await asyncio.gather(
        *[behavior.forecast(forecast_request()) for _ in range(3)]
    )
    assert sorted(result["reused"] for result in results) == [False, True, True]
    assert len(seen["task"]) == 1


async def test_a_forecast_needs_the_resources_and_reports_failures(
    monkeypatch, behavior, mpas, forecast_request
):
    seen = stand_in(monkeypatch, behavior, mpas)
    monkeypatch.setattr(
        _ModelBehavior,
        "_configured_resources",
        staticmethod(lambda: {"service", "compute"}),
    )
    with pytest.raises(
        RuntimeError, match="Running a forecast needs the resource 'mpi'"
    ):
        await behavior.forecast(forecast_request())
    seen["mpas"].assert_not_awaited()
    monkeypatch.setattr(
        _ModelBehavior,
        "_configured_resources",
        staticmethod(lambda: {"service", "compute", "mpi"}),
    )
    stand_in(monkeypatch, behavior, mpas, answer={"error": "atmosphere failed. log"})
    with pytest.raises(
        RuntimeError, match="Running a forecast failed: atmosphere failed"
    ):
        await behavior.forecast(forecast_request())


# The physics suite


def stand_in_tables(monkeypatch, behavior, mpas, make=True, error=None):
    """Replace the Thompson tables' task, which makes them unless told not to."""
    share = Path(mpas["prefix"]) / "share" / "MPAS" / "core_atmosphere"

    def task(prefix, **kwargs):
        assert prefix == mpas["prefix"] and kwargs["executor"] == ["compute"]
        if make and error is None:
            for name in _forecast.THOMPSON_TABLES:
                (share / name).write_bytes(b"table")
        return done_future(error=error)

    tables = Mock(side_effect=task)
    monkeypatch.setattr(behavior, "_thompson_tables", tables)
    return tables


async def test_a_forecast_runs_mpas_s_default_suite_without_thompson_tables(
    monkeypatch, behavior, mpas, forecast_request
):
    seen = stand_in(monkeypatch, behavior, mpas)
    tables = stand_in_tables(monkeypatch, behavior, mpas)
    await behavior.forecast(forecast_request())
    ((config, _, record, _),) = seen["task"]
    update = config["mpas"]["namelist"]["update_values"]
    assert update["physics"] == {"config_physics_suite": "mesoscale_reference"}
    assert record["namelist"]["physics"] == update["physics"]
    tables.assert_not_called()


async def test_a_convection_permitting_forecast_makes_the_thompson_tables_once(
    monkeypatch, behavior, mpas, forecast_request, tmp_path
):
    seen = stand_in(monkeypatch, behavior, mpas)
    tables = stand_in_tables(monkeypatch, behavior, mpas)
    request = forecast_request(physics_suite="convection_permitting")
    await behavior.forecast(request)
    ((config, _, record, _),) = seen["task"]
    update = config["mpas"]["namelist"]["update_values"]
    assert update["physics"] == {"config_physics_suite": "convection_permitting"}
    # Made beside the install, and linked into the run with the other tables
    ((_, kwargs),) = [(c.args, c.kwargs) for c in tables.call_args_list]
    assert kwargs["stderr"] == str(
        tmp_path / "mpas" / "logs" / "thompson_tables.stderr"
    )
    links = config["mpas"]["files_to_link"]
    assert set(_forecast.THOMPSON_TABLES) <= set(links)
    # Another run of this install has them already
    await behavior.forecast({**request, "run_dir": str(tmp_path / "run" / "again")})
    assert tables.call_count == 1 and len(seen["task"]) == 2
    # A run made with another suite is not reused
    await behavior.forecast(forecast_request())
    assert len(seen["task"]) == 3


async def test_a_thompson_scheme_of_the_namelist_makes_the_tables_too(
    monkeypatch, behavior, mpas, forecast_request
):
    stand_in(monkeypatch, behavior, mpas)
    tables = stand_in_tables(monkeypatch, behavior, mpas)
    await behavior.forecast(
        forecast_request(namelist={"physics": {"config_microp_scheme": "mp_thompson"}})
    )
    assert tables.call_count == 1


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"physics_suite": "hrrrv5"}, "physics_suite must be one of"),
        (
            {
                "namelist": {
                    "physics": {"config_physics_suite": "convection_permitting"}
                }
            },
            "physics.config_physics_suite is set by the agent",
        ),
    ],
)
async def test_a_suite_is_one_mpas_has_and_set_by_the_request(
    monkeypatch, behavior, mpas, forecast_request, changes, message
):
    stand_in(monkeypatch, behavior, mpas)
    with pytest.raises(ValueError, match=message):
        await behavior.forecast(forecast_request(**changes))


@pytest.mark.parametrize(
    ("make", "error", "message"),
    [
        (
            True,
            BashExitFailure("tables", 3),
            r"Making the Thompson tables failed \(exit 3\), see "
            r".*thompson_tables.stderr",
        ),
        (True, OSError("worker lost"), "Making the Thompson tables failed: worker"),
        (False, None, "Making the Thompson tables finished but .* lacks them"),
    ],
)
async def test_thompson_tables_that_cannot_be_made_fail_the_forecast(
    monkeypatch, behavior, mpas, forecast_request, make, error, message
):
    seen = stand_in(monkeypatch, behavior, mpas)
    stand_in_tables(monkeypatch, behavior, mpas, make=make, error=error)
    with pytest.raises(RuntimeError, match=message):
        await behavior.forecast(forecast_request(physics_suite="convection_permitting"))
    assert seen["task"] == []
