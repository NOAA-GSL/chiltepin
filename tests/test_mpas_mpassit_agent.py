# SPDX-License-Identifier: Apache-2.0
"""Tests of the MPASSIT agent's actions, with its tasks stood in."""

import asyncio
import datetime as dt
import json
import logging
import os
import pickle
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from netCDF4 import Dataset
from parsl.app.errors import BashExitFailure

from chiltepin.agents.mpas import MPASSITAgent, _mpassit
from chiltepin.agents.mpas import mpassit as module
from chiltepin.agents.mpas.mpassit import COMMIT, REPOSITORY, _MPASSITBehavior
from tests.test_mpas_mpassit_config import regional_mesh

SHORT = COMMIT[:7]
GRID = {
    "type": "lambert",
    "nx": 10,
    "ny": 8,
    "dx": 10000.0,
    "dy": 10000.0,
    "ref_lat": 40.0,
    "ref_lon": -105.0,
    "truelat1": 40.0,
    "stand_lon": -105.0,
}
STAMPS = ("2024-06-01_12.00.00", "2024-06-01_18.00.00")


def done_future(result=None, error=None):
    future = Future()
    if error is None:
        future.set_result(result)
    else:
        future.set_exception(error)
    return future


@pytest.fixture(autouse=True)
def no_extra_variables(monkeypatch):
    """Leave the table of variables UPP reads out of the lists, but for its own test."""
    monkeypatch.setattr(_mpassit._variables, "VARIABLES", ())


@pytest.fixture
def behavior(monkeypatch):
    monkeypatch.setattr(
        _MPASSITBehavior,
        "_configured_resources",
        staticmethod(lambda: {"service", "compute", "mpi"}),
    )
    return _MPASSITBehavior()


def installed(mpassit_dir):
    """Make what a finished MPASSIT build leaves, and return its mpassit."""
    prefix = Path(mpassit_dir) / SHORT
    (prefix / "bin").mkdir(parents=True)
    executable = prefix / "bin" / "mpassit"
    executable.write_text("#!/bin/sh\n")
    executable.chmod(0o755)
    parm = prefix / "share" / "parm"
    parm.mkdir(parents=True)
    (parm / "histlist_2d").write_text("surface_pressure PSFC\n")
    (parm / "histlist_3d").write_text("theta T\nni QNICE\n")
    (parm / "histlist_soil").write_text("tslb TSLB\n")
    (parm / "diaglist").write_text("t2m T2\n")
    (prefix / ".installed").write_text(f"MPASSIT {REPOSITORY} {COMMIT}\n")
    return executable


def stand_in_builds(monkeypatch, behavior, fail=None, make=True):
    """Replace the download and build tasks, which make an install unless told not to."""
    calls = []

    def download(directory, **kwargs):
        calls.append(("download", directory, kwargs))
        return done_future(error=fail.get("download") if fail else None)

    def build(directory, **kwargs):
        calls.append(("build", directory, kwargs))
        if make and not (fail and "build" in fail):
            installed(directory)
        return done_future(error=fail.get("build") if fail else None)

    monkeypatch.setattr(behavior, "_download_mpassit", Mock(side_effect=download))
    monkeypatch.setattr(behavior, "_build_mpassit", Mock(side_effect=build))
    return calls


# Settings, scripts and installs


def test_the_agent_is_exported():
    import chiltepin.agents.mpas as mpas

    assert "MPASSITAgent" in mpas.__all__
    assert mpas.MPASSITAgent is MPASSITAgent
    assert not hasattr(mpas, "_MPASSITBehavior")


def test_the_behavior_s_settings():
    behavior = _MPASSITBehavior()
    assert (behavior.build_jobs, behavior.ranks_per_node) == (4, None)
    other = _MPASSITBehavior(build_jobs=16, ranks_per_node=8)
    assert (other.build_jobs, other.ranks_per_node) == (16, 8)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"build_jobs": 0}, "build_jobs must be a whole number from 1 to 64"),
        ({"build_jobs": True}, "build_jobs must be"),
        ({"build_jobs": 65}, "build_jobs must be"),
        ({"ranks_per_node": 0}, "ranks_per_node must be a positive integer"),
        ({"ranks_per_node": True}, "ranks_per_node must be"),
        ({"ranks_per_node": 2.0}, "ranks_per_node must be"),
    ],
)
def test_invalid_settings_are_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _MPASSITBehavior(**kwargs)


def test_the_task_geometry_fills_nodes():
    assert _MPASSITBehavior()._geometry(6) == {
        "num_nodes": 1,
        "num_ranks": 6,
        "ranks_per_node": 6,
    }
    assert _MPASSITBehavior(ranks_per_node=4)._geometry(6) == {
        "num_nodes": 2,
        "num_ranks": 6,
        "ranks_per_node": 4,
    }


def test_the_download_script(behavior):
    script = _MPASSITBehavior._download_mpassit.func(behavior, "/exp/tools/mpassit")
    assert "set -eu -o pipefail" in script
    assert f"source=/exp/tools/mpassit/src-{SHORT}" in script
    assert f"https://github.com/{REPOSITORY}/archive/{COMMIT}.tar.gz" in script
    assert f"> ../src-{SHORT}.sha256" in script


def test_the_build_script(behavior):
    script = _MPASSITBehavior._build_mpassit.func(behavior, "/exp/tools/mpassit")
    assert 'cmake -S . -B _build -DCMAKE_INSTALL_PREFIX="$prefix"' in script
    assert "cmake --build _build -j 4" in script and "cmake --install _build" in script
    assert f"prefix=/exp/tools/mpassit/{SHORT}" in script
    assert f"checksum=/exp/tools/mpassit/src-{SHORT}.sha256" in script
    assert 'cp -r parm "$prefix/share/parm"' in script
    # The install is marked complete last, with what it was built from
    assert script.index('mv "$prefix/.installed.tmp"') > script.index("cmake --install")
    assert REPOSITORY in script and COMMIT in script
    assert 'rm -rf "$source" "$checksum"' in script


async def test_the_behavior_is_picklable_while_requests_wait():
    """Task submission pickles the behavior while an install holds its lock."""
    behavior = _MPASSITBehavior(build_jobs=8)
    lock = behavior._locks.setdefault("install:/x", asyncio.Lock())
    await lock.acquire()
    waiter = asyncio.create_task(lock.acquire())
    await asyncio.sleep(0.05)
    restored = pickle.loads(pickle.dumps(behavior))
    assert restored.build_jobs == 8 and restored._locks == {}
    lock.release()
    await waiter
    lock.release()


async def test_mpassit_is_built_on_service_and_compute(monkeypatch, behavior, tmp_path):
    mpassit_dir = tmp_path / "mpassit"
    calls = stand_in_builds(monkeypatch, behavior)
    executable = await behavior.install_mpassit(str(mpassit_dir))
    assert executable == str(mpassit_dir / SHORT / "bin" / "mpassit")
    (download, directory, kwargs), build = calls
    assert (download, directory, kwargs["executor"]) == (
        "download",
        str(mpassit_dir),
        ["service"],
    )
    assert kwargs["stdout"] == str(mpassit_dir / "logs" / "mpassit_download.stdout")
    assert build[2]["executor"] == ["compute"]
    assert build[2]["stderr"] == str(mpassit_dir / "logs" / "mpassit_build.stderr")
    # Built, it is not built again
    assert await behavior.install_mpassit(str(mpassit_dir)) == executable
    assert len(calls) == 2


def test_an_install_marked_done_without_mpassit_is_not_one(tmp_path):
    executable = installed(tmp_path / "mpassit")
    executable.unlink()
    assert _MPASSITBehavior._executable(tmp_path / "mpassit" / SHORT) is None


@pytest.mark.parametrize(
    ("fail", "message"),
    [
        (
            {"download": BashExitFailure("download", 8)},
            r"MPASSIT download failed \(exit 8\), see .*mpassit_download.stderr",
        ),
        (
            {"build": BashExitFailure("build", 2)},
            r"MPASSIT build failed \(exit 2\), see .*mpassit_build.stderr",
        ),
        ({"build": OSError("worker lost")}, "MPASSIT build failed: worker lost"),
    ],
)
async def test_a_failed_install_says_where_its_log_is(
    monkeypatch, behavior, tmp_path, fail, message
):
    stand_in_builds(monkeypatch, behavior, fail=fail)
    with pytest.raises(RuntimeError, match=message):
        await behavior.install_mpassit(str(tmp_path / "mpassit"))


async def test_a_build_that_installs_no_mpassit_fails(monkeypatch, behavior, tmp_path):
    stand_in_builds(monkeypatch, behavior, make=False)
    with pytest.raises(RuntimeError, match="finished but .* has no mpassit, see"):
        await behavior.install_mpassit(str(tmp_path / "mpassit"))


async def test_installing_needs_service_and_compute(monkeypatch, tmp_path):
    monkeypatch.setattr(
        _MPASSITBehavior,
        "_configured_resources",
        staticmethod(lambda: {"compute", "_parsl_internal"}),
    )
    with pytest.raises(
        RuntimeError,
        match=r"Installing MPASSIT needs the resource 'service'.*\['compute'\]",
    ):
        await _MPASSITBehavior().install_mpassit(str(tmp_path / "mpassit"))


async def test_without_a_workflow_the_resources_are_not_checked(monkeypatch, tmp_path):
    behavior = _MPASSITBehavior()
    stand_in_builds(monkeypatch, behavior)
    await behavior.install_mpassit(str(tmp_path / "mpassit"))


async def test_a_path_must_be_one(behavior):
    with pytest.raises(ValueError, match="mpassit_dir must be a non-empty path"):
        await behavior.install_mpassit(" ")


# Running MPASSIT


def write_output(path, variables):
    """Write a netCDF file of MPAS's or MPASSIT's, with these variables."""
    with Dataset(path, "w") as data:
        data.createDimension("Time", 1)
        data.createDimension("y", 2)
        data.createDimension("x", 2)
        for name, values in variables.items():
            if np.ndim(values) == 3:
                data.createVariable(name, "f4", ("Time", "y", "x"))[:] = values
            else:
                data.createVariable(name, "f4", ("x",))[:] = values
    return str(path)


def forecast_run(tmp_path, stamps=STAMPS, region=False, extra=()):
    """Make a forecast's run, as forecast() leaves it, and return its run_dir."""
    run = tmp_path / "cycle" / "forecast"
    run.mkdir(parents=True)
    ics = tmp_path / "cycle" / "make_ics"
    ics.mkdir()
    mesh = tmp_path / "meshes" / "box"
    mesh.mkdir(parents=True)
    init = ics / "init.nc"
    if region:
        regional_mesh(init)
    else:
        init.write_text("initial conditions")
    for ranks in (2, 4):
        (mesh / f"box.graph.info.part.{ranks}").write_text("partition")
    history = [
        write_output(
            run / f"history.{stamp}.nc",
            {
                "surface_pressure": [0, 1],
                "theta": [0, 1],
                "tslb": [0, 1],
                **{name: [0, 1] for name in extra},
            },
        )
        for stamp in stamps
    ]
    diagnostics = [
        write_output(
            run / f"diag.{stamp}.nc",
            {"t2m": [0, 1], **{name: [0, 1] for name in extra}},
        )
        for stamp in stamps
    ]
    (ics / "ics.json").write_text(
        json.dumps({"init": str(init), "static": str(mesh / "box.static.nc")})
    )
    (run / "forecast.json").write_text(
        json.dumps(
            {
                "start": "2024-06-01T12:00:00",
                "ics": str(ics),
                "history": history,
                "diagnostics": diagnostics,
            }
        )
    )
    return run


def request_of(tmp_path, **changes):
    return {
        "forecast": str(tmp_path / "cycle" / "forecast"),
        "mpassit_dir": str(tmp_path / "tools" / "mpassit"),
        "run_dir": str(tmp_path / "cycle" / "mpassit"),
        "target_grid": GRID,
        **changes,
    }


def stand_in_runs(monkeypatch, behavior, answers=None):
    """Replace the task of a time, which writes its file and answers.

    An answer is an error to raise, ``{"error": ...}``, or the variables of
    the file to write.
    """
    calls = []

    def run(config, start, when, lists, **kwargs):
        calls.append((config, start, when, lists, kwargs))
        answer = (answers or {}).get(when, {"U": np.zeros((1, 2, 2))})
        if isinstance(answer, BaseException):
            return done_future(error=answer)
        if "error" in answer:
            return done_future(answer)
        output = config["mpassit"]["namelist"]["update_values"]["config"]
        write_output(output["output_file"], answer)
        return done_future({})

    monkeypatch.setattr(behavior, "_run_time", Mock(side_effect=run))
    return calls


async def test_each_time_runs_on_mpi_from_the_forecast(monkeypatch, behavior, tmp_path):
    forecast = forecast_run(tmp_path)
    installed(tmp_path / "tools" / "mpassit")
    calls = stand_in_runs(monkeypatch, behavior)
    result = await behavior.run_mpassit(request_of(tmp_path, ranks=4))
    run = tmp_path / "cycle" / "mpassit"
    assert [stamp for _, _, stamp, _, _ in calls] == list(STAMPS)
    config, start, _, lists, kwargs = calls[-1]
    assert start == "2024-06-01T12:00:00"
    assert kwargs["executor"] == ["mpi"]
    assert kwargs["chiltepin_task_geometry"]["num_ranks"] == 4
    # The lists keep only what the files have
    assert lists == {
        "histlist_2d": "surface_pressure PSFC\n",
        "histlist_3d": "theta T\n",
        "histlist_soil": "tslb TSLB\n",
        "diaglist": "t2m T2\n",
    }
    mpassit = config["mpassit"]
    assert mpassit["execution"]["executable"] == str(
        tmp_path / "tools" / "mpassit" / SHORT / "bin" / "mpassit"
    )
    # Each time runs in a directory of its own, in a new directory beside run_dir
    rundir = Path(mpassit["rundir"])
    assert rundir.name == STAMPS[-1] and rundir.parent.name.startswith(".mpassit.new-")
    namelist = mpassit["namelist"]["update_values"]["config"]
    assert namelist["grid_file_input_grid"] == str(
        tmp_path / "cycle" / "make_ics" / "init.nc"
    )
    assert namelist["hist_file_input_grid"] == str(
        forecast / f"history.{STAMPS[-1]}.nc"
    )
    assert namelist["diag_file_input_grid"] == str(forecast / f"diag.{STAMPS[-1]}.nc")
    assert namelist["block_decomp_file"] == str(
        tmp_path / "meshes" / "box" / "box.graph.info.part.4"
    )
    assert namelist["target_grid_type"] == "lambert" and namelist["nx"] == 10
    # The run took run_dir's place, with its record and files
    assert sorted(os.listdir(tmp_path / "cycle")) == ["forecast", "make_ics", "mpassit"]
    record = json.loads((run / "mpassit.json").read_text())
    assert record == {key: result[key] for key in record}
    assert record["mpassit"] == {"repository": REPOSITORY, "commit": COMMIT}
    assert record["forecast"] == str(forecast)
    assert record["forecast_md5"] == module._MPASSITBehavior._md5(
        forecast / "forecast.json"
    )
    assert record["target_grid"] == GRID
    assert record["dropped"] == {"histlist_3d": ["ni"]}
    assert record["outputs"] == [
        {
            "path": str(run / f"mpassit.{stamp}.nc"),
            "time": f"2024-06-01T{stamp[11:13]}:00:00Z",
            "missing": {},
        }
        for stamp in STAMPS
    ]
    assert all(Path(output["path"]).is_file() for output in record["outputs"])
    assert result["run_dir"] == str(run)
    assert result["record"] == str(run / "mpassit.json")
    assert result["reused"] is False


async def test_the_variables_upp_reads_are_added_to_the_lists_the_task_gets(
    monkeypatch, behavior, tmp_path
):
    monkeypatch.setattr(
        _mpassit._variables,
        "VARIABLES",
        (
            ("histlist_2d", "hfx", "HFX", True),
            ("histlist_2d", "znt", "ZNT", False),
            ("diaglist", "swdnb", "SWDOWN", False),
        ),
    )
    forecast_run(tmp_path, extra=("hfx", "swdnb"))
    installed(tmp_path / "tools" / "mpassit")
    calls = stand_in_runs(monkeypatch, behavior)
    result = await behavior.run_mpassit(request_of(tmp_path))
    lists = calls[0][3]
    # Those the files have, which a forecast's streams write, and not ZNT, which they lack
    assert lists["histlist_2d"] == "surface_pressure PSFC\nhfx\t\tHFX\n"
    assert lists["diaglist"] == "t2m T2\nswdnb\t\tSWDOWN\n"
    assert result["dropped"] == {"histlist_2d": ["znt"], "histlist_3d": ["ni"]}


async def test_a_run_of_the_same_forecast_and_grid_is_reused(
    monkeypatch, behavior, tmp_path
):
    forecast_run(tmp_path)
    installed(tmp_path / "tools" / "mpassit")
    calls = stand_in_runs(monkeypatch, behavior)
    first = await behavior.run_mpassit(request_of(tmp_path))
    again = await behavior.run_mpassit(request_of(tmp_path, ranks=2))
    assert again == {**first, "reused": True} and len(calls) == 2
    # Another grid, or overwrite, runs it again, in place of the earlier run
    await behavior.run_mpassit(request_of(tmp_path, target_grid={**GRID, "nx": 12}))
    await behavior.run_mpassit(request_of(tmp_path), overwrite=True)
    assert len(calls) == 6
    assert sorted(os.listdir(tmp_path / "cycle")) == ["forecast", "make_ics", "mpassit"]


def _spoil_outputs(run, outputs):
    """Write the run's record again, with other outputs than it made."""
    record = json.loads((run / "mpassit.json").read_text())
    record["outputs"] = outputs
    (run / "mpassit.json").write_text(json.dumps(record))


@pytest.mark.parametrize(
    "spoil",
    [
        lambda run: (run / "mpassit.json").write_text("not JSON"),
        lambda run: (run / "mpassit.json").write_text("[]"),
        lambda run: _spoil_outputs(run, None),
        lambda run: _spoil_outputs(run, ["not a dict"]),
        lambda run: _spoil_outputs(run, [{"time": "no path"}]),
        lambda run: (run / f"mpassit.{STAMPS[0]}.nc").unlink(),
    ],
)
async def test_a_run_whose_record_or_files_are_spoiled_runs_again(
    monkeypatch, behavior, tmp_path, spoil
):
    forecast_run(tmp_path)
    installed(tmp_path / "tools" / "mpassit")
    calls = stand_in_runs(monkeypatch, behavior)
    await behavior.run_mpassit(request_of(tmp_path))
    spoil(tmp_path / "cycle" / "mpassit")
    result = await behavior.run_mpassit(request_of(tmp_path))
    assert result["reused"] is False and len(calls) == 4


async def test_the_default_grid_is_derived_from_the_mesh(
    monkeypatch, behavior, tmp_path
):
    forecast_run(tmp_path, region=True)
    installed(tmp_path / "tools" / "mpassit")
    calls = stand_in_runs(monkeypatch, behavior)
    request = request_of(tmp_path)
    del request["target_grid"]
    result = await behavior.run_mpassit(request)
    assert result["target_grid"]["type"] == "lambert"
    namelist = calls[0][0]["mpassit"]["namelist"]["update_values"]["config"]
    assert namelist["nx"] == result["target_grid"]["nx"]
    # On one rank, no partition is read
    assert "block_decomp_file" not in namelist


async def test_mpassit_is_built_first_if_it_is_not(monkeypatch, behavior, tmp_path):
    forecast_run(tmp_path)
    builds = stand_in_builds(monkeypatch, behavior)
    stand_in_runs(monkeypatch, behavior)
    await behavior.run_mpassit(request_of(tmp_path))
    assert [name for name, _, _ in builds] == ["download", "build"]


async def test_missing_values_are_recorded_and_logged(
    monkeypatch, behavior, tmp_path, caplog
):
    forecast_run(tmp_path)
    installed(tmp_path / "tools" / "mpassit")
    u = np.full((1, 2, 2), -9999.0)
    t = np.zeros((1, 2, 2))
    t[0, 0, 0] = -9999.0
    stand_in_runs(monkeypatch, behavior, {STAMPS[1]: {"U": u, "T": t}})
    with caplog.at_level(logging.WARNING, logger="chiltepin.agents.mpas.mpassit"):
        result = await behavior.run_mpassit(request_of(tmp_path))
    assert result["outputs"][0]["missing"] == {}
    assert result["outputs"][1]["missing"] == {"U": 4, "T": 1}
    assert "have 5 missing values, which" in caplog.text


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        ({"error": "MPASSIT failed at 18. The end"}, "MPASSIT failed at 18. The end"),
        (OSError("worker lost"), "OSError: worker lost"),
    ],
)
async def test_a_time_that_fails_fails_the_run_and_leaves_run_dir(
    monkeypatch, behavior, tmp_path, answer, message
):
    forecast_run(tmp_path)
    installed(tmp_path / "tools" / "mpassit")
    calls = stand_in_runs(monkeypatch, behavior, {STAMPS[0]: answer})
    with pytest.raises(RuntimeError, match=f"Running MPASSIT failed: {message}"):
        await behavior.run_mpassit(request_of(tmp_path))
    # The other time still ran, and nothing is left of the run
    assert len(calls) == 2
    assert sorted(os.listdir(tmp_path / "cycle")) == ["forecast", "make_ics"]


async def test_a_run_that_cannot_take_run_dir_s_place_leaves_the_earlier_one(
    monkeypatch, behavior, tmp_path
):
    forecast_run(tmp_path)
    installed(tmp_path / "tools" / "mpassit")
    stand_in_runs(monkeypatch, behavior)
    await behavior.run_mpassit(request_of(tmp_path))
    run = tmp_path / "cycle" / "mpassit"
    record = (run / "mpassit.json").read_text()
    rename = Path.rename

    def fail_into_run_dir(self, target):
        if Path(target) == run and self.name.startswith(".mpassit.new-"):
            raise OSError("cannot rename")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", fail_into_run_dir)
    with pytest.raises(OSError, match="cannot rename"):
        await behavior.run_mpassit(request_of(tmp_path), overwrite=True)
    assert (run / "mpassit.json").read_text() == record
    assert sorted(os.listdir(tmp_path / "cycle")) == ["forecast", "make_ics", "mpassit"]


async def test_a_run_dir_of_something_else_is_not_replaced(behavior, tmp_path):
    forecast_run(tmp_path)
    run = tmp_path / "cycle" / "mpassit"
    run.mkdir()
    (run / "notes.txt").write_text("mine")
    with pytest.raises(FileExistsError, match="not a run of MPASSIT"):
        await behavior.run_mpassit(request_of(tmp_path))
    (run / "notes.txt").unlink()
    run.rmdir()
    run.write_text("a file")
    with pytest.raises(FileExistsError, match="not a run of MPASSIT"):
        await behavior.run_mpassit(request_of(tmp_path))


async def test_an_empty_run_dir_is_used(monkeypatch, behavior, tmp_path):
    forecast_run(tmp_path)
    installed(tmp_path / "tools" / "mpassit")
    stand_in_runs(monkeypatch, behavior)
    (tmp_path / "cycle" / "mpassit").mkdir()
    result = await behavior.run_mpassit(request_of(tmp_path))
    assert result["reused"] is False


async def test_running_mpassit_needs_mpi(monkeypatch, tmp_path):
    forecast_run(tmp_path)
    monkeypatch.setattr(
        _MPASSITBehavior,
        "_configured_resources",
        staticmethod(lambda: {"service", "compute"}),
    )
    with pytest.raises(RuntimeError, match="Running MPASSIT needs the resource 'mpi'"):
        await _MPASSITBehavior().run_mpassit(request_of(tmp_path))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"forecast": None}, "forecast must be a non-empty path"),
        ({"mpassit_dir": ""}, "mpassit_dir must be a non-empty path"),
        ({"run_dir": 3}, "run_dir must be a non-empty path"),
        ({"ranks": 0}, "ranks must be a positive integer, got 0"),
        ({"ranks": True}, "ranks must be a positive integer"),
        ({"ranks": 3}, r"3 ranks need the mesh's partition .*box.graph.info.part.3"),
        ({"target_grid": {"type": "x"}}, "target_grid's type must be one of"),
        ({"vtable": "x"}, "Unknown request keys: vtable. Valid keys: forecast"),
    ],
)
async def test_a_request_that_is_wrong_is_refused(behavior, tmp_path, changes, message):
    forecast_run(tmp_path)
    with pytest.raises(ValueError, match=message):
        await behavior.run_mpassit(request_of(tmp_path, **changes))


async def test_requests_that_are_not_ones_are_refused(behavior):
    with pytest.raises(ValueError, match="The request must be a dict, got list"):
        await behavior.run_mpassit([])
    with pytest.raises(ValueError, match="overwrite must be True or False"):
        await behavior.run_mpassit({}, overwrite="yes")


async def test_a_forecast_that_is_not_there_is_refused(behavior, tmp_path):
    with pytest.raises(ValueError, match="has no run of a forecast. Run the forecast"):
        await behavior.run_mpassit(request_of(tmp_path))
    forecast = forecast_run(tmp_path)
    (forecast / f"diag.{STAMPS[0]}.nc").unlink()
    with pytest.raises(ValueError, match=r"is missing 1 of its files, such as .*diag"):
        await behavior.run_mpassit(request_of(tmp_path))


# The task of a time


class FakeMPASSIT:
    """Stands in for uwtools' MPASSIT driver, which writes the file it is told to."""

    runs = []
    ready = True
    write = True
    values = {"U": np.zeros((1, 2, 2))}

    def __init__(self, cycle, leadtime, config):
        self.cycle, self.leadtime, self.config = cycle, leadtime, config

    def run(self):
        FakeMPASSIT.runs.append(self)
        rundir = Path(self.config["mpassit"]["rundir"])
        (rundir / "runscript.mpassit.out").write_text("MPASSIT's output")
        namelist = self.config["mpassit"]["namelist"]["update_values"]["config"]
        if FakeMPASSIT.write:
            write_output(namelist["output_file"], FakeMPASSIT.values)
        return Mock(ready=FakeMPASSIT.ready)


@pytest.fixture
def fake_uwtools(monkeypatch):
    import uwtools.api.mpassit

    FakeMPASSIT.runs = []
    FakeMPASSIT.ready = True
    FakeMPASSIT.write = True
    FakeMPASSIT.values = {"U": np.zeros((1, 2, 2)), "XLAT": [1, 2]}
    monkeypatch.setattr(uwtools.api.mpassit, "MPASSIT", FakeMPASSIT)
    return FakeMPASSIT


def task_config(tmp_path):
    return {
        "mpassit": {
            "execution": {"executable": "/bin/mpassit"},
            "namelist": {
                "update_values": {"config": {"output_file": str(tmp_path / "out.nc")}}
            },
            "rundir": str(tmp_path / "18"),
        }
    }


def test_the_task_writes_the_lists_and_runs_mpassit(fake_uwtools, behavior, tmp_path):
    lists = {"diaglist": "t2m T2\n"}
    done = _MPASSITBehavior._run_time.func(
        behavior, task_config(tmp_path), "2024-06-01T12:00:00", STAMPS[1], lists
    )
    assert done == {}
    (run,) = fake_uwtools.runs
    assert run.cycle == dt.datetime(2024, 6, 1, 12)
    assert run.leadtime == dt.timedelta(hours=6)
    assert (tmp_path / "18" / "diaglist").read_text() == "t2m T2\n"


@pytest.mark.parametrize(("ready", "write"), [(False, True), (True, False)])
def test_a_run_that_fails_or_writes_nothing_is_an_error(
    fake_uwtools, behavior, tmp_path, ready, write
):
    fake_uwtools.ready, fake_uwtools.write = ready, write
    done = _MPASSITBehavior._run_time.func(
        behavior, task_config(tmp_path), "2024-06-01T12:00:00", STAMPS[1], {}
    )
    assert done == {
        "error": f"MPASSIT failed at {STAMPS[1]}. The end of its log:\nMPASSIT's output"
    }


def test_a_run_that_raises_is_an_error(fake_uwtools, behavior, tmp_path):
    (tmp_path / "18").mkdir()
    done = _MPASSITBehavior._run_time.func(
        behavior, task_config(tmp_path), "2024-06-01T12:00:00", STAMPS[1], {}
    )
    assert done["error"].startswith("FileExistsError: ")


def test_the_end_of_a_log_that_was_not_written(tmp_path):
    assert module._tail(tmp_path / "log") == f"({tmp_path / 'log'} was not written)"
    (tmp_path / "log").write_text("x" * 3000 + "the end")
    assert module._tail(tmp_path / "log").endswith("the end")
    assert len(module._tail(tmp_path / "log")) == 2000
