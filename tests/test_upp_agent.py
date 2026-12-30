# SPDX-License-Identifier: Apache-2.0
"""Tests of the UPP agent's actions, with its tasks stood in."""

import asyncio
import datetime as dt
import hashlib
import json
import os
import pickle
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import Mock

import pytest
from parsl.app.errors import BashExitFailure

from chiltepin.agents.upp import UPPAgent, _control, _mpas
from chiltepin.agents.upp import upp as module
from chiltepin.agents.upp.upp import COMMIT, REPOSITORY, _UPPBehavior

SHORT = COMMIT[:7]
START = "2024-06-01T12:00:00"
TIMES = ("2024-06-01T12:00:00Z", "2024-06-01T18:00:00Z")
THOMPSON = {"physics": {"config_physics_suite": "convection_permitting"}}
WSM6 = {"physics": {"config_physics_suite": "mesoscale_reference"}}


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
        _UPPBehavior,
        "_configured_resources",
        staticmethod(lambda: {"service", "compute", "mpi"}),
    )
    return _UPPBehavior()


def installed(upp_dir):
    """Make what a finished UPP install leaves, and return its upp.x."""
    prefix = Path(upp_dir) / SHORT
    (prefix / "bin").mkdir(parents=True)
    executable = prefix / "bin" / "upp.x"
    executable.write_text("#!/bin/sh\n")
    executable.chmod(0o755)
    share = prefix / "share"
    (share / "control").mkdir(parents=True)
    for suite in _mpas.SUITES:
        (share / "control" / f"{suite}.txt").write_text(f"{suite}\n")
    (share / "parm").mkdir()
    (share / "parm" / _control.TABLE).write_text("table\n")
    (share / "fix").mkdir()
    for name in _control.LOOKUPS:
        (share / "fix" / name).write_text("lookup\n")
    (prefix / ".installed").write_text(
        f"UPP {REPOSITORY} {COMMIT}\n"
        + "".join(f"left_out {suite} {_mpas.digest(suite)}\n" for suite in _mpas.SUITES)
    )
    return executable


def stand_in_builds(monkeypatch, behavior, fail=None, make=True):
    """Replace the install's tasks, which make an install unless told not to."""
    calls = []
    fail = fail or {}

    def download(directory, **kwargs):
        calls.append(("download", directory, kwargs))
        return done_future(error=fail.get("download"))

    def build(directory, **kwargs):
        calls.append(("build", directory, kwargs))
        return done_future(error=fail.get("build"))

    def controls(directory, **kwargs):
        calls.append(("controls", directory, kwargs))
        if "controls" in fail:
            answer = fail["controls"]
            if isinstance(answer, BaseException):
                return done_future(error=answer)
            return done_future(answer)
        if make:
            installed(directory)
        return done_future({})

    monkeypatch.setattr(behavior, "_download_upp", Mock(side_effect=download))
    monkeypatch.setattr(behavior, "_build_upp", Mock(side_effect=build))
    monkeypatch.setattr(behavior, "_make_controls", Mock(side_effect=controls))
    return calls


# Settings, scripts and installs


def test_the_agent_is_exported():
    import chiltepin.agents.upp as upp

    assert upp.__all__ == ["UPPAgent"]
    assert upp.UPPAgent is UPPAgent
    assert not hasattr(upp, "_UPPBehavior")


def test_the_behavior_s_settings():
    behavior = _UPPBehavior()
    assert (behavior.build_jobs, behavior.ranks_per_node) == (4, None)
    other = _UPPBehavior(build_jobs=16, ranks_per_node=8)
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
        _UPPBehavior(**kwargs)


def test_the_task_geometry_fills_nodes():
    assert _UPPBehavior()._geometry(6) == {
        "num_nodes": 1,
        "num_ranks": 6,
        "ranks_per_node": 6,
    }
    assert _UPPBehavior(ranks_per_node=4)._geometry(6) == {
        "num_nodes": 2,
        "num_ranks": 6,
        "ranks_per_node": 4,
    }


def test_the_download_script(behavior):
    script = _UPPBehavior._download_upp.func(behavior, "/exp/tools/upp")
    assert "set -eu -o pipefail" in script
    assert f"source=/exp/tools/upp/src-{SHORT}" in script
    assert f"https://github.com/{REPOSITORY}/archive/{COMMIT}.tar.gz" in script
    assert f"> ../src-{SHORT}.sha256" in script


def test_the_build_script(behavior):
    script = _UPPBehavior._build_upp.func(behavior, "/exp/tools/upp")
    assert (
        'cmake -S . -B _build -DCMAKE_INSTALL_PREFIX="$prefix" -DBUILD_WITH_WRFIO=ON'
        in script
    )
    assert "cmake --build _build -j 4" in script and "cmake --install _build" in script
    assert f"prefix=/exp/tools/upp/{SHORT}" in script
    # A failed earlier install is removed first
    assert script.index('rm -rf "$prefix"') < script.index("cmake -S")
    assert 'cp -r parm "$prefix/share/parm"' in script
    assert 'cp fix/*.dat "$prefix/share/fix/"' in script
    assert 'cp "$checksum" "$prefix/share/source.sha256"' in script
    # Marking the install done is the control files' task's
    assert ".installed" not in script


async def test_the_behavior_is_picklable_while_requests_wait():
    """Task submission pickles the behavior while an install holds its lock."""
    behavior = _UPPBehavior(build_jobs=8)
    lock = behavior._locks.setdefault("install:/x", asyncio.Lock())
    await lock.acquire()
    waiter = asyncio.create_task(lock.acquire())
    await asyncio.sleep(0.05)
    restored = pickle.loads(pickle.dumps(behavior))
    assert restored.build_jobs == 8 and restored._locks == {}
    lock.release()
    await waiter
    lock.release()


async def test_upp_is_built_on_service_and_compute(monkeypatch, behavior, tmp_path):
    upp_dir = tmp_path / "upp"
    calls = stand_in_builds(monkeypatch, behavior)
    executable = await behavior.install_upp(str(upp_dir))
    assert executable == str(upp_dir / SHORT / "bin" / "upp.x")
    download, build, controls = calls
    assert (download[0], download[1], download[2]["executor"]) == (
        "download",
        str(upp_dir),
        ["service"],
    )
    assert download[2]["stdout"] == str(upp_dir / "logs" / "upp_download.stdout")
    assert build[2]["executor"] == ["compute"]
    assert build[2]["stderr"] == str(upp_dir / "logs" / "upp_build.stderr")
    # The control files are made once the build is done, on compute
    assert controls[2]["executor"] == ["compute"]
    assert len(controls[2]["inputs"]) == 1
    # Built, it is not built again
    assert await behavior.install_upp(str(upp_dir)) == executable
    assert len(calls) == 3


@pytest.mark.parametrize("damage", ["marker", "control", "executable", "lists"])
def test_an_install_without_its_files_is_not_one(tmp_path, damage):
    executable = installed(tmp_path / "upp")
    prefix = tmp_path / "upp" / SHORT
    if damage == "marker":
        (prefix / ".installed").unlink()
    elif damage == "control":
        (prefix / "share" / "control" / "wsm6.txt").unlink()
    elif damage == "lists":
        # Its control files leave out other fields, as an earlier agent's did
        (prefix / ".installed").write_text(
            f"UPP {REPOSITORY} {COMMIT}\nleft_out wsm6 other\n"
        )
    else:
        executable.unlink()
    assert _UPPBehavior._executable(prefix) is None


@pytest.mark.parametrize(
    ("fail", "message"),
    [
        (
            {"download": BashExitFailure("download", 8)},
            r"UPP download failed \(exit 8\), see .*upp_download.stderr",
        ),
        (
            {"build": BashExitFailure("build", 2)},
            r"UPP build failed \(exit 2\), see .*upp_build.stderr",
        ),
        ({"build": OSError("worker lost")}, "UPP build failed: worker lost"),
        (
            {"controls": {"error": "RuntimeError: no flat file"}},
            "Making UPP's control files failed: RuntimeError: no flat file",
        ),
        ({"controls": OSError("worker lost")}, "UPP controls failed: worker lost"),
    ],
)
async def test_a_failed_install_says_why(
    monkeypatch, behavior, tmp_path, fail, message
):
    stand_in_builds(monkeypatch, behavior, fail=fail)
    with pytest.raises(RuntimeError, match=message):
        await behavior.install_upp(str(tmp_path / "upp"))


async def test_a_build_that_installs_no_upp_fails(monkeypatch, behavior, tmp_path):
    stand_in_builds(monkeypatch, behavior, make=False)
    with pytest.raises(RuntimeError, match="finished but .* has no upp.x or control"):
        await behavior.install_upp(str(tmp_path / "upp"))


async def test_installing_needs_service_and_compute(monkeypatch, tmp_path):
    monkeypatch.setattr(
        _UPPBehavior,
        "_configured_resources",
        staticmethod(lambda: {"compute", "_parsl_internal"}),
    )
    with pytest.raises(
        RuntimeError,
        match=r"Installing UPP needs the resource 'service'.*\['compute'\]",
    ):
        await _UPPBehavior().install_upp(str(tmp_path / "upp"))


async def test_without_a_workflow_the_resources_are_not_checked(monkeypatch, tmp_path):
    behavior = _UPPBehavior()
    stand_in_builds(monkeypatch, behavior)
    await behavior.install_upp(str(tmp_path / "upp"))


def test_without_a_workflow_there_are_no_resources_to_check():
    assert _UPPBehavior._configured_resources() is None


async def test_a_path_must_be_one(behavior):
    with pytest.raises(ValueError, match="upp_dir must be a non-empty path"):
        await behavior.install_upp(" ")


# The task that makes the control files


def unfinished(upp_dir):
    """Make what the build leaves before the control files: the source and share."""
    prefix = Path(upp_dir) / SHORT
    (prefix / "share").mkdir(parents=True)
    (prefix / "share" / "source.sha256").write_text("abc123\n")
    (Path(upp_dir) / f"src-{SHORT}").mkdir()
    (Path(upp_dir) / f"src-{SHORT}.sha256").write_text("abc123\n")
    return prefix


def test_the_control_files_are_made_and_the_install_marked(monkeypatch, tmp_path):
    prefix = unfinished(tmp_path / "upp")
    shares = []

    def make(share):
        shares.append(share)
        return {"thompson": "1" * 32, "wsm6": "2" * 32}

    monkeypatch.setattr(_mpas, "make_controls", make)
    done = _UPPBehavior._make_controls.func(_UPPBehavior(), str(tmp_path / "upp"))
    assert done == {} and shares == [prefix / "share"]
    assert (prefix / ".installed").read_text() == (
        f"UPP {REPOSITORY} {COMMIT}\nsha256 abc123\ncontrol thompson {'1' * 32}\n"
        f"control wsm6 {'2' * 32}\nleft_out thompson {_mpas.digest('thompson')}\n"
        f"left_out wsm6 {_mpas.digest('wsm6')}\n"
    )
    # The source is no longer needed
    assert sorted(os.listdir(tmp_path / "upp")) == [SHORT]


def test_control_files_that_cannot_be_made_leave_the_install_unmarked(
    monkeypatch, tmp_path
):
    prefix = unfinished(tmp_path / "upp")

    def make(share):
        raise ValueError("UPP's files are not the version")

    monkeypatch.setattr(_mpas, "make_controls", make)
    done = _UPPBehavior._make_controls.func(_UPPBehavior(), str(tmp_path / "upp"))
    assert done == {"error": "ValueError: UPP's files are not the version"}
    assert not (prefix / ".installed").exists()
    assert (tmp_path / "upp" / f"src-{SHORT}").is_dir()


# Running UPP


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def mpassit_run(tmp_path, namelist=THOMPSON, times=TIMES):
    """Make a forecast's record and a run of MPASSIT on it, and return its run_dir."""
    forecast = tmp_path / "cycle" / "forecast"
    forecast.mkdir(parents=True)
    (forecast / "forecast.json").write_text(
        json.dumps({"start": START, "namelist": namelist})
    )
    run = tmp_path / "cycle" / "mpassit"
    run.mkdir()
    outputs = []
    for time in times:
        stamp = time.rstrip("Z").replace("T", "_").replace(":", ".")
        path = run / f"mpassit.{stamp}.nc"
        path.write_text("netCDF")
        outputs.append({"path": str(path), "time": time, "missing": {}})
    (run / "mpassit.json").write_text(
        json.dumps(
            {
                "forecast": str(forecast),
                "forecast_md5": md5(forecast / "forecast.json"),
                "outputs": outputs,
            }
        )
    )
    return run


def request_of(tmp_path, **changes):
    request = {
        "mpassit": str(tmp_path / "cycle" / "mpassit"),
        "upp_dir": str(tmp_path / "tools" / "upp"),
        "run_dir": str(tmp_path / "cycle" / "upp"),
        **changes,
    }
    return {key: value for key, value in request.items() if value is not None}


def stand_in_runs(monkeypatch, behavior, answers=None):
    """Replace the task of a time, which writes its GRIB2 files and answers.

    An answer is an error to raise, or ``{"error": ...}``.
    """
    calls = []

    def run(config, start, valid, **kwargs):
        calls.append((config, start, valid, kwargs))
        answer = (answers or {}).get(valid)
        if isinstance(answer, BaseException):
            return done_future(error=answer)
        if answer is not None:
            return done_future(answer)
        rundir = Path(config["upp"]["rundir"])
        rundir.mkdir(parents=True)
        hours = int(valid[11:13]) - 12
        files = {}
        for name in ("POSTPRS", "POSTNAT", "POSTTWO"):
            path = rundir / f"{name}.GrbF{hours:02d}"
            path.write_text(name)
            if name == "POSTTWO":
                Path(f"{path}.stats").write_text("1:0:TMP")
            files[name] = str(path)
        return done_future(
            {
                "files": files,
                "messages": {"POSTPRS": 2, "POSTNAT": 3, "POSTTWO": 1},
                "not_found": ["PREC_ACC_C"],
            }
        )

    monkeypatch.setattr(behavior, "_run_time", Mock(side_effect=run))
    return calls


async def test_each_time_runs_on_mpi_from_mpassit_s_files(
    monkeypatch, behavior, tmp_path
):
    mpassit = mpassit_run(tmp_path)
    executable = installed(tmp_path / "tools" / "upp")
    share = executable.parent.parent / "share"
    calls = stand_in_runs(monkeypatch, behavior)
    result = await behavior.run_upp(request_of(tmp_path, ranks=2))
    run = tmp_path / "cycle" / "upp"
    assert [(start, valid) for _, start, valid, _ in calls] == [
        (START, time) for time in TIMES
    ]
    config, _, _, kwargs = calls[1]
    assert kwargs["executor"] == ["mpi"]
    assert kwargs["chiltepin_task_geometry"] == {
        "num_nodes": 1,
        "num_ranks": 2,
        "ranks_per_node": 2,
    }
    upp = config["upp"]
    # The forecast is Thompson's, so its control file is
    assert upp["control_file"] == str(share / "control" / "thompson.txt")
    assert upp["execution"]["executable"] == str(executable)
    name = "mpassit.2024-06-01_18.00.00.nc"
    assert upp["files_to_link"] == {
        "params_grib2_tbl_new": str(share / "parm" / "params_grib2_tbl_new"),
        **{lookup: str(share / "fix" / lookup) for lookup in _control.LOOKUPS},
        name: str(mpassit / name),
    }
    assert upp["namelist"]["update_values"]["model_inputs"]["filename"] == name
    # Each time runs in its own directory of the run, which takes run_dir's place
    assert upp["rundir"].endswith("/2024-06-01_18.00.00")
    assert Path(upp["rundir"]).parent.name.startswith(".upp.new-")
    record = json.loads((run / "upp.json").read_text())
    assert record == {key: result[key] for key in record}
    assert record["upp"] == {"repository": REPOSITORY, "commit": COMMIT}
    assert record["mpassit"] == str(mpassit)
    assert record["mpassit_md5"] == md5(mpassit / "mpassit.json")
    assert record["suite"] == "thompson"
    assert record["left_out"] == _mpas.digest("thompson")
    assert record["control_md5"] == md5(share / "control" / "thompson.txt")
    assert record["outputs"][1] == {
        "time": TIMES[1],
        "files": {
            name: str(run / f"{name}.GrbF06")
            for name in ("POSTPRS", "POSTNAT", "POSTTWO")
        },
        "messages": {"POSTPRS": 2, "POSTNAT": 3, "POSTTWO": 1},
        "not_found": ["PREC_ACC_C"],
    }
    # The files of every time are side by side, with their statistics
    assert (run / "POSTTWO.GrbF00").read_text() == "POSTTWO"
    assert (run / "POSTTWO.GrbF06.stats").is_file()
    assert result["run_dir"] == str(run)
    assert result["record"] == str(run / "upp.json")
    assert result["reused"] is False


async def test_a_wsm6_forecast_uses_its_own_control_file(
    monkeypatch, behavior, tmp_path
):
    mpassit_run(tmp_path, namelist=WSM6)
    installed(tmp_path / "tools" / "upp")
    calls = stand_in_runs(monkeypatch, behavior)
    result = await behavior.run_upp(request_of(tmp_path))
    assert calls[0][0]["upp"]["control_file"].endswith("/control/wsm6.txt")
    assert result["suite"] == "wsm6"
    assert result["left_out"] == _mpas.digest("wsm6")


async def test_a_run_of_the_same_files_is_reused(monkeypatch, behavior, tmp_path):
    mpassit_run(tmp_path)
    installed(tmp_path / "tools" / "upp")
    calls = stand_in_runs(monkeypatch, behavior)
    first = await behavior.run_upp(request_of(tmp_path))
    again = await behavior.run_upp(request_of(tmp_path, ranks=4))
    assert again == {**first, "reused": True} and len(calls) == 2
    # overwrite runs it again, in place of the earlier run
    await behavior.run_upp(request_of(tmp_path), overwrite=True)
    assert len(calls) == 4
    assert sorted(os.listdir(tmp_path / "cycle")) == ["forecast", "mpassit", "upp"]


def _spoil_outputs(run, outputs):
    """Write the run's record again, with other outputs than it made."""
    record = json.loads((run / "upp.json").read_text())
    record["outputs"] = outputs
    (run / "upp.json").write_text(json.dumps(record))


@pytest.mark.parametrize(
    "spoil",
    [
        lambda run: (run / "upp.json").write_text("not JSON"),
        lambda run: (run / "upp.json").write_text("[]"),
        lambda run: (run / "POSTTWO.GrbF06").unlink(),
        lambda run: _spoil_outputs(run, "not a list"),
        lambda run: _spoil_outputs(run, [{"files": "not a dict"}]),
        lambda run: _spoil_outputs(run, ["not a dict"]),
    ],
)
async def test_a_run_whose_record_or_files_are_spoiled_runs_again(
    monkeypatch, behavior, tmp_path, spoil
):
    mpassit_run(tmp_path)
    installed(tmp_path / "tools" / "upp")
    calls = stand_in_runs(monkeypatch, behavior)
    await behavior.run_upp(request_of(tmp_path))
    spoil(tmp_path / "cycle" / "upp")
    assert (await behavior.run_upp(request_of(tmp_path)))["reused"] is False
    assert len(calls) == 4


async def test_another_run_of_mpassit_or_another_suite_runs_again(
    monkeypatch, behavior, tmp_path
):
    mpassit = mpassit_run(tmp_path)
    installed(tmp_path / "tools" / "upp")
    calls = stand_in_runs(monkeypatch, behavior)
    await behavior.run_upp(request_of(tmp_path))
    # MPASSIT ran again, so its record is another
    record = json.loads((mpassit / "mpassit.json").read_text())
    record["target_grid"] = {"nx": 20}
    (mpassit / "mpassit.json").write_text(json.dumps(record))
    assert (await behavior.run_upp(request_of(tmp_path)))["reused"] is False
    # The control file is another, as an install made again would make
    control = tmp_path / "tools" / "upp" / SHORT / "share" / "control" / "thompson.txt"
    control.write_text("another control file\n")
    assert (await behavior.run_upp(request_of(tmp_path)))["reused"] is False
    assert len(calls) == 6


async def test_upp_is_built_first_if_it_is_not(monkeypatch, behavior, tmp_path):
    mpassit_run(tmp_path)
    builds = stand_in_builds(monkeypatch, behavior)
    stand_in_runs(monkeypatch, behavior)
    await behavior.run_upp(request_of(tmp_path))
    assert [stage for stage, *_ in builds] == ["download", "build", "controls"]


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        ({"error": "UPP failed at 18. The end"}, "UPP failed at 18. The end"),
        (OSError("worker lost"), "OSError: worker lost"),
    ],
)
async def test_a_time_that_fails_fails_the_run_and_leaves_run_dir(
    monkeypatch, behavior, tmp_path, answer, message
):
    mpassit_run(tmp_path)
    installed(tmp_path / "tools" / "upp")
    calls = stand_in_runs(monkeypatch, behavior, {TIMES[0]: answer})
    with pytest.raises(RuntimeError, match=f"Running UPP failed: {message}"):
        await behavior.run_upp(request_of(tmp_path))
    # The other time still ran, and nothing is left of the run
    assert len(calls) == 2
    assert sorted(os.listdir(tmp_path / "cycle")) == ["forecast", "mpassit"]


async def test_a_run_that_cannot_take_run_dir_s_place_leaves_the_earlier_one(
    monkeypatch, behavior, tmp_path
):
    mpassit_run(tmp_path)
    installed(tmp_path / "tools" / "upp")
    stand_in_runs(monkeypatch, behavior)
    await behavior.run_upp(request_of(tmp_path))
    run = tmp_path / "cycle" / "upp"
    record = (run / "upp.json").read_text()
    rename = Path.rename

    def fail_into_run_dir(self, target):
        if Path(target) == run and self.name.startswith(".upp.new-"):
            raise OSError("cannot rename")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", fail_into_run_dir)
    with pytest.raises(OSError, match="cannot rename"):
        await behavior.run_upp(request_of(tmp_path), overwrite=True)
    assert (run / "upp.json").read_text() == record
    assert sorted(os.listdir(tmp_path / "cycle")) == ["forecast", "mpassit", "upp"]


async def test_a_run_dir_of_something_else_is_not_replaced(behavior, tmp_path):
    mpassit_run(tmp_path)
    run = tmp_path / "cycle" / "upp"
    run.mkdir()
    (run / "notes.txt").write_text("mine")
    with pytest.raises(FileExistsError, match="not a run of UPP"):
        await behavior.run_upp(request_of(tmp_path))
    (run / "notes.txt").unlink()
    run.rmdir()
    run.write_text("a file")
    with pytest.raises(FileExistsError, match="not a run of UPP"):
        await behavior.run_upp(request_of(tmp_path))


async def test_an_empty_run_dir_is_used(monkeypatch, behavior, tmp_path):
    mpassit_run(tmp_path)
    installed(tmp_path / "tools" / "upp")
    stand_in_runs(monkeypatch, behavior)
    (tmp_path / "cycle" / "upp").mkdir()
    assert (await behavior.run_upp(request_of(tmp_path)))["reused"] is False


async def test_running_upp_needs_mpi(monkeypatch, tmp_path):
    mpassit_run(tmp_path)
    monkeypatch.setattr(
        _UPPBehavior,
        "_configured_resources",
        staticmethod(lambda: {"service", "compute"}),
    )
    with pytest.raises(RuntimeError, match="Running UPP needs the resource 'mpi'"):
        await _UPPBehavior().run_upp(request_of(tmp_path))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"mpassit": ""}, "mpassit must be a non-empty path"),
        ({"upp_dir": 3}, "upp_dir must be a non-empty path"),
        ({"run_dir": " "}, "run_dir must be a non-empty path"),
        ({"ranks": 0}, "ranks must be a positive integer, got 0"),
        ({"ranks": True}, "ranks must be a positive integer"),
        ({"forecast": "x"}, "Unknown request keys: forecast. Valid keys: mpassit"),
    ],
)
async def test_a_request_that_is_wrong_is_refused(behavior, tmp_path, changes, message):
    mpassit_run(tmp_path)
    with pytest.raises(ValueError, match=message):
        await behavior.run_upp(request_of(tmp_path, **changes))


async def test_requests_that_are_not_ones_are_refused(behavior):
    with pytest.raises(ValueError, match="The request must be a dict, got list"):
        await behavior.run_upp([])
    with pytest.raises(ValueError, match="overwrite must be True or False"):
        await behavior.run_upp({}, overwrite="yes")


async def test_mpassit_s_files_must_be_there_and_of_the_forecast(behavior, tmp_path):
    with pytest.raises(ValueError, match="has no run of MPASSIT. Run MPASSIT first"):
        await behavior.run_upp(request_of(tmp_path))
    mpassit = mpassit_run(tmp_path)
    (mpassit / "mpassit.2024-06-01_18.00.00.nc").unlink()
    with pytest.raises(ValueError, match=r"is missing 1 of its files, such as .*18"):
        await behavior.run_upp(request_of(tmp_path))
    # A forecast that ran again is not the one MPASSIT interpolated
    forecast = tmp_path / "cycle" / "forecast" / "forecast.json"
    forecast.write_text(json.dumps({"start": START, "namelist": WSM6}))
    with pytest.raises(ValueError, match="were made from another run of the forecast"):
        await behavior.run_upp(request_of(tmp_path))


async def test_two_times_of_one_forecast_hour_are_refused(behavior, tmp_path):
    mpassit_run(tmp_path, times=("2024-06-01T18:00:00Z", "2024-06-01T18:30:00Z"))
    with pytest.raises(
        ValueError,
        match="has two times of forecast hour 6, 2024-06-01T18:00:00Z and "
        "2024-06-01T18:30:00Z, whose files UPP would name alike",
    ):
        await behavior.run_upp(request_of(tmp_path))


async def test_a_run_of_mpassit_with_no_files_is_refused(behavior, tmp_path):
    mpassit_run(tmp_path, times=())
    with pytest.raises(ValueError, match="is missing all of its files"):
        await behavior.run_upp(request_of(tmp_path))


async def test_a_forecast_with_other_microphysics_is_refused(behavior, tmp_path):
    mpassit_run(tmp_path, namelist={"physics": {"config_microp_scheme": "mp_kessler"}})
    with pytest.raises(ValueError, match="not 'mp_kessler'"):
        await behavior.run_upp(request_of(tmp_path))


# The task of a time


class FakeUPP:
    """Stands in for uwtools' UPP driver, which writes the files it is told to."""

    runs = []
    ready = True
    write = True

    def __init__(self, cycle, leadtime, config):
        self.cycle, self.leadtime, self.config = cycle, leadtime, config
        rundir = Path(config["upp"]["rundir"])
        self.output = {"paths": [rundir / "POSTPRS.GrbF06", rundir / "POSTTWO.GrbF06"]}

    def run(self):
        FakeUPP.runs.append(self)
        rundir = Path(self.config["upp"]["rundir"])
        (rundir / "runscript.upp.out").write_text(
            " Error:  -1 QKE not found in mpassit.nc\n UPP's output\n"
        )
        if FakeUPP.write:
            for path in self.output["paths"]:
                path.write_bytes(b"GRIB" + bytes(4) + (16).to_bytes(8, "big"))
        return Mock(ready=FakeUPP.ready)


@pytest.fixture
def fake_uwtools(monkeypatch):
    import uwtools.api.upp

    FakeUPP.runs = []
    FakeUPP.ready = True
    FakeUPP.write = True
    monkeypatch.setattr(uwtools.api.upp, "UPP", FakeUPP)
    # No statistics, as without wgrib2
    monkeypatch.setattr(module._control.shutil, "which", lambda name: None)
    return FakeUPP


def task_config(tmp_path):
    return {"upp": {"rundir": str(tmp_path / "18"), "control_file": "x"}}


def test_the_task_runs_upp_and_reads_what_it_wrote(fake_uwtools, behavior, tmp_path):
    done = _UPPBehavior._run_time.func(behavior, task_config(tmp_path), START, TIMES[1])
    (run,) = fake_uwtools.runs
    assert run.cycle == dt.datetime(2024, 6, 1, 12)
    assert run.leadtime == dt.timedelta(hours=6)
    assert done == {
        "files": {
            "POSTPRS": str(tmp_path / "18" / "POSTPRS.GrbF06"),
            "POSTTWO": str(tmp_path / "18" / "POSTTWO.GrbF06"),
        },
        "messages": {"POSTPRS": 1, "POSTTWO": 1},
        "not_found": ["QKE"],
    }


@pytest.mark.parametrize(("ready", "write"), [(False, True), (True, False)])
def test_a_run_that_fails_or_writes_nothing_is_an_error(
    fake_uwtools, behavior, tmp_path, ready, write
):
    fake_uwtools.ready, fake_uwtools.write = ready, write
    done = _UPPBehavior._run_time.func(behavior, task_config(tmp_path), START, TIMES[1])
    assert done == {
        "error": f"UPP failed at {TIMES[1]}. The end of its log:\n"
        " Error:  -1 QKE not found in mpassit.nc\n UPP's output\n"
    }


def test_a_run_that_raises_is_an_error(fake_uwtools, behavior, tmp_path):
    (tmp_path / "18").mkdir()
    done = _UPPBehavior._run_time.func(behavior, task_config(tmp_path), START, TIMES[1])
    assert done["error"].startswith("FileExistsError: ")


def test_the_end_of_a_log_that_was_not_written(tmp_path):
    assert module._tail(tmp_path / "log") == f"({tmp_path / 'log'} was not written)"
    (tmp_path / "log").write_text("x" * 3000 + "the end")
    assert module._tail(tmp_path / "log").endswith("the end")
    assert len(module._tail(tmp_path / "log")) == 2000
