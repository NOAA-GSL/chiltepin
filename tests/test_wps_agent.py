# SPDX-License-Identifier: Apache-2.0
"""Tests of the WPS agent's actions, with its tasks stood in."""

import json
import os
import struct
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import Mock

import pytest
from parsl.app.errors import BashExitFailure

from chiltepin.agents.wps import WPSAgent
from chiltepin.agents.wps import wps as module
from chiltepin.agents.wps.wps import _WPSBehavior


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
        _WPSBehavior,
        "_configured_resources",
        staticmethod(lambda: {"service", "compute"}),
    )
    return _WPSBehavior()


def installed(wps_dir, version="4.7.0", name="ungrib.exe"):
    """Make what a finished WPS build leaves, and return its ungrib."""
    prefix = Path(wps_dir) / version
    (prefix / "bin").mkdir(parents=True)
    ungrib = prefix / "bin" / name
    ungrib.write_text("#!/bin/sh\n")
    ungrib.chmod(0o755)
    tables = prefix / "share" / "Variable_Tables"
    tables.mkdir(parents=True)
    (tables / "Vtable.GFS").write_text("the GFS Vtable\n")
    (tables / "Vtable.raphrrr").write_text("the RAP and HRRR Vtable\n")
    (prefix / ".installed").write_text("WPS 4.7.0\nsha256 abc\n")
    return ungrib


def stand_in_builds(monkeypatch, behavior, wps_dir, fail=None, make=True):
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

    monkeypatch.setattr(behavior, "_download_wps", Mock(side_effect=download))
    monkeypatch.setattr(behavior, "_build_wps", Mock(side_effect=build))
    return calls


def test_the_agent_is_exported():
    import chiltepin.agents.wps as wps

    assert wps.__all__ == ["WPSAgent"]
    assert wps.WPSAgent is WPSAgent


def test_the_behavior_s_settings():
    behavior = _WPSBehavior()
    assert (behavior.wps_version, behavior.build_jobs) == ("4.7.0", 4)
    other = _WPSBehavior(wps_version="4.6", build_jobs=16)
    assert (other.wps_version, other.build_jobs) == ("4.6", 16)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"wps_version": "latest"}, "wps_version must be a release number"),
        ({"wps_version": "4"}, "wps_version must be a release number"),
        ({"wps_version": 4.7}, "wps_version must be a release number"),
        ({"build_jobs": 0}, "build_jobs must be a whole number from 1 to 64"),
        ({"build_jobs": True}, "build_jobs must be"),
        ({"build_jobs": 65}, "build_jobs must be"),
    ],
)
def test_invalid_settings_are_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _WPSBehavior(**kwargs)


def test_the_download_script(behavior):
    script = _WPSBehavior._download_wps.func(behavior, "/exp/tools/wps")
    assert "set -eu -o pipefail" in script
    assert "source=/exp/tools/wps/src-4.7.0" in script
    assert "https://github.com/wrf-model/WPS/archive/refs/tags/v4.7.0.tar.gz" in script
    assert "sha256sum wps.tar.gz" in script and "> ../src-4.7.0.sha256" in script


def test_the_build_script(behavior):
    script = _WPSBehavior._build_wps.func(behavior, "/exp/tools/wps")
    # CMake finds the compilers, and the settings are chosen by the one it found
    assert "./configure_new" not in script and "CPATH" not in script
    assert 'cmake -S . -B _build -DCMAKE_INSTALL_PREFIX="$prefix"' in script
    assert '-DCMAKE_PROJECT_INCLUDE="$settings/wps_compilers.cmake"' in script
    assert "-DUSE_WRF=OFF -DBUILD_EXTERNALS=ON" in script
    assert "cmake --build _build -j 4" in script and "cmake --install _build" in script
    assert 'cp -r ungrib/Variable_Tables "$prefix/share/"' in script
    assert 'cp -r "$settings" "$prefix/share/chiltepin-cmake"' in script
    assert "prefix=/exp/tools/wps/4.7.0" in script
    # The install is marked complete last, with what it was built from and with
    assert "cat _build/chiltepin-compilers.txt" in script
    assert script.index(".installed") > script.index("cmake --install")
    quoted = _WPSBehavior._build_wps.func(behavior, "/exp dir/tools")
    assert "prefix='/exp dir/tools/4.7.0'" in quoted


def test_the_build_script_writes_the_compiler_settings(behavior, tmp_path):
    """The script's lines that write the settings make copies of the package's files."""
    import subprocess

    settings = tmp_path / "settings"
    lines = _WPSBehavior._cmake_settings()
    subprocess.run(["bash", "-euc", lines], env={"settings": str(settings)}, check=True)
    package = sorted(
        p.relative_to(module.CMAKE_SETTINGS) for p in module.CMAKE_SETTINGS.rglob("*")
    )
    written = sorted(p.relative_to(settings) for p in settings.rglob("*"))
    assert written == package
    for name in package:
        if (module.CMAKE_SETTINGS / name).is_file():
            assert (settings / name).read_text() == (
                module.CMAKE_SETTINGS / name
            ).read_text()
    names = {p.stem for p in (settings / "compilers").iterdir()}
    assert {"GNU", "IntelLLVM", "Intel", "NVHPC", "PGI", "Cray"} <= names
    assert lines in _WPSBehavior._build_wps.func(behavior, "/exp/tools/wps")


def test_each_compiler_s_settings_make_big_endian_files():
    for path in (module.CMAKE_SETTINGS / "compilers").glob("*.cmake"):
        text = path.read_text()
        if path.stem == "PGI":
            assert 'include("${CMAKE_CURRENT_LIST_DIR}/NVHPC.cmake")' in text
            continue
        assert 'set(WPS_DEFINITIONS "-D_UNDERSCORE -DBYTESWAP' in text, path
        assert any(
            flag in text for flag in ("big-endian", "big_endian", "byteswapio")
        ), path


async def test_the_behavior_is_picklable_while_requests_wait():
    """Task submission pickles the behavior while an install holds its lock."""
    import asyncio
    import pickle

    behavior = _WPSBehavior(build_jobs=8)
    lock = behavior._install_locks.setdefault("/exp/tools/wps/4.7.0", asyncio.Lock())
    await lock.acquire()
    waiter = asyncio.create_task(lock.acquire())
    await asyncio.sleep(0.05)
    restored = pickle.loads(pickle.dumps(behavior))
    assert (restored.wps_version, restored.build_jobs) == ("4.7.0", 8)
    assert restored._install_locks == {}
    lock.release()
    await waiter
    lock.release()


async def test_wps_is_built_on_service_and_compute(monkeypatch, behavior, tmp_path):
    wps_dir = tmp_path / "wps"
    calls = stand_in_builds(monkeypatch, behavior, wps_dir)
    ungrib = await behavior.install_wps(str(wps_dir))
    assert ungrib == str(wps_dir / "4.7.0" / "bin" / "ungrib.exe")
    (download, directory, kwargs), build = calls
    assert (download, directory, kwargs["executor"]) == (
        "download",
        str(wps_dir),
        ["service"],
    )
    assert kwargs["stdout"] == str(wps_dir / "logs" / "wps_download.stdout")
    assert build[2]["executor"] == ["compute"]
    assert build[2]["stderr"] == str(wps_dir / "logs" / "wps_build.stderr")
    # Built, it is not built again
    assert await behavior.install_wps(str(wps_dir)) == ungrib
    assert len(calls) == 2


def test_an_install_marked_done_without_ungrib_is_not_one(tmp_path):
    ungrib = installed(tmp_path / "wps")
    ungrib.unlink()
    assert _WPSBehavior._executable(tmp_path / "wps" / "4.7.0") is None


async def test_an_install_s_ungrib_by_either_name(behavior, tmp_path):
    installed(tmp_path / "wps", name="ungrib")
    assert (await behavior.install_wps(str(tmp_path / "wps"))).endswith("/bin/ungrib")


@pytest.mark.parametrize(
    ("fail", "message"),
    [
        (
            {"download": BashExitFailure("download", 8)},
            r"WPS download failed \(exit 8\)",
        ),
        (
            {"build": BashExitFailure("build", 2)},
            r"WPS build failed \(exit 2\), see .*wps_build.stderr",
        ),
        ({"download": OSError("worker lost")}, "WPS download failed: worker lost"),
    ],
)
async def test_a_failed_install_says_where_its_log_is(
    monkeypatch, behavior, tmp_path, fail, message
):
    stand_in_builds(monkeypatch, behavior, tmp_path / "wps", fail=fail)
    with pytest.raises(RuntimeError, match=message):
        await behavior.install_wps(str(tmp_path / "wps"))


async def test_a_build_that_installs_no_ungrib_fails(monkeypatch, behavior, tmp_path):
    stand_in_builds(monkeypatch, behavior, tmp_path / "wps", make=False)
    with pytest.raises(
        RuntimeError, match="The WPS build finished but .* has no ungrib"
    ):
        await behavior.install_wps(str(tmp_path / "wps"))


async def test_installing_needs_service_and_compute(monkeypatch, behavior, tmp_path):
    calls = stand_in_builds(monkeypatch, behavior, tmp_path / "wps")
    monkeypatch.setattr(
        _WPSBehavior, "_configured_resources", staticmethod(lambda: {"compute"})
    )
    with pytest.raises(
        RuntimeError, match="Installing WPS needs the resource 'service'"
    ):
        await behavior.install_wps(str(tmp_path / "wps"))
    assert calls == []
    with pytest.raises(ValueError, match="wps_dir must be a non-empty path"):
        await behavior.install_wps(" ")


async def test_without_a_workflow_the_resources_are_not_checked(monkeypatch):
    logger = Mock()
    monkeypatch.setattr(module, "logger", logger)
    assert _WPSBehavior._configured_resources() is None
    assert "No workflow is loaded" in logger.warning.call_args.args[0]
    _WPSBehavior()._require_resources("Anything", "compute")


# Running ungrib


def input_data(tmp_path, source="GFS", grid="1p00", **extra):
    """Stage two GRIB files and write their run's input data manifest."""
    run = tmp_path / "exp" / "2024060112"
    files = []
    for role, hour in (("ics", 0), ("lbcs", 6)):
        path = run / role / f"gfs.t12z.pgrb2.1p00.f{hour:03d}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"GRIB" + bytes(10) + b"7777")
        files.append(
            {
                "role": role,
                "forecast_hour": hour,
                "valid_time": f"2024-06-01T{12 + hour}:00:00Z",
                "name": path.name,
                "path": str(path),
                "status": "downloaded",
                "size": 18,
                "md5": f"m{hour}",
            }
        )
    manifest = {"source": source, "grid": grid, "cycle": "2024060112", "complete": True}
    manifest.update(extra, files=files)
    path = run / "input_data.json"
    path.write_text(json.dumps(manifest))
    return path


def request_of(tmp_path, **changes):
    request = {
        "input_data": str(input_data(tmp_path)),
        "run_dir": str(tmp_path / "exp" / "2024060112" / "ungrib"),
        "wps_dir": str(tmp_path / "exp" / "tools" / "wps"),
    }
    return {**request, **changes}


def stand_in_ungrib(monkeypatch, behavior, answer=None, error=None):
    """Replace the task running ungrib, answering with its record, as made."""
    calls = []

    def run(config, cycle, run_dir, custom, record, **kwargs):
        calls.append((config, cycle, run_dir, custom, record, kwargs))
        if error is not None:
            return done_future(error=error)
        if answer is not None:
            return done_future(answer)
        made = json.loads(json.dumps(record))
        for output in made["outputs"]:
            Path(output["path"]).parent.mkdir(parents=True, exist_ok=True)
            Path(output["path"]).write_text("intermediate")
            output["fields"] = {"TT": [100000.0]}
        Path(run_dir, "ungrib.json").write_text(json.dumps(made))
        return done_future(made)

    monkeypatch.setattr(behavior, "_run_ungrib", Mock(side_effect=run))
    return calls


async def test_ungrib_runs_on_compute_from_the_manifest(
    monkeypatch, behavior, tmp_path
):
    request = request_of(tmp_path)
    ungrib = installed(request["wps_dir"])
    calls = stand_in_ungrib(monkeypatch, behavior)
    result = await behavior.run_ungrib(request)
    ((config, cycle, run_dir, custom, record, kwargs),) = calls
    assert kwargs == {"executor": ["compute"]}
    assert (cycle, run_dir, custom) == ("2024060112", request["run_dir"], None)
    vtable = (
        Path(request["wps_dir"]) / "4.7.0" / "share" / "Variable_Tables" / "Vtable.GFS"
    )
    assert config["ungrib"]["vtable"] == str(vtable)
    assert config["ungrib"]["execution"] == {"executable": str(ungrib)}
    assert (config["ungrib"]["start"], config["ungrib"]["stop"]) == (
        "2024-06-01T12:00:00",
        "2024-06-01T18:00:00",
    )
    assert record["vtable"] == {
        "name": "Vtable.GFS",
        "source": str(vtable),
        "md5": behavior._md5(str(vtable)),
    }
    assert record["wps_version"] == "4.7.0"
    assert record["inputs"][0] == {
        "path": str(tmp_path / "exp/2024060112/ics/gfs.t12z.pgrb2.1p00.f000"),
        "size": 18,
        "md5": "m0",
    }
    assert (record["start"], record["stop"], record["step_hours"]) == (
        "2024-06-01T12:00:00Z",
        "2024-06-01T18:00:00Z",
        6,
    )
    run = Path(request["run_dir"])
    assert [o["path"] for o in result["outputs"]] == [
        str(run / "FILE:2024-06-01_12"),
        str(run / "FILE:2024-06-01_18"),
    ]
    assert result["reused"] is False and result["run_dir"] == str(run)
    assert result["record"] == str(run / "ungrib.json")


async def test_a_run_of_the_same_files_is_reused(monkeypatch, behavior, tmp_path):
    request = request_of(tmp_path)
    installed(request["wps_dir"])
    calls = stand_in_ungrib(monkeypatch, behavior)
    first = await behavior.run_ungrib(request)
    again = await behavior.run_ungrib(request)
    assert again["reused"] is True and len(calls) == 1
    assert again["outputs"] == first["outputs"]
    # Asked again from scratch, or once an output is gone, it runs again
    await behavior.run_ungrib(request, overwrite=True)
    os.remove(first["outputs"][1]["path"])
    await behavior.run_ungrib(request)
    assert len(calls) == 3


async def test_a_run_of_other_files_or_another_vtable_is_not_reused(
    monkeypatch, behavior, tmp_path
):
    request = request_of(tmp_path)
    installed(request["wps_dir"])
    calls = stand_in_ungrib(monkeypatch, behavior)
    await behavior.run_ungrib(request)
    tables = Path(request["wps_dir"]) / "4.7.0" / "share" / "Variable_Tables"
    (tables / "Vtable.GFS").write_text("a changed Vtable\n")
    await behavior.run_ungrib(request)
    assert len(calls) == 2
    # A record that is not one, or not of the outputs, is not reused
    record = Path(request["run_dir"]) / "ungrib.json"
    for broken in ("{not json", "[]", json.dumps({"vtable": calls[1][4]["vtable"]})):
        record.write_text(broken)
        await behavior.run_ungrib(request)
    assert len(calls) == 5
    kept = json.loads(json.dumps(calls[1][4]))
    kept["outputs"] = kept["outputs"][:1]
    record.write_text(json.dumps(kept))
    await behavior.run_ungrib(request)
    assert len(calls) == 6


async def test_a_vtable_of_your_own_is_used(monkeypatch, behavior, tmp_path):
    custom = tmp_path / "Vtable.mine"
    custom.write_text("my Vtable\n")
    request = request_of(tmp_path, vtable=str(custom))
    installed(request["wps_dir"])
    calls = stand_in_ungrib(monkeypatch, behavior)
    result = await behavior.run_ungrib(request)
    assert calls[0][3] == str(custom)
    assert result["vtable"]["name"] == "Vtable.mine"
    assert result["vtable"]["source"] == str(custom)
    # And a source WPS has no Vtable for can use one
    other = request_of(tmp_path, vtable=str(custom))
    other["input_data"] = str(input_data(tmp_path, source="NAM", grid="awphys"))
    await behavior.run_ungrib(other, overwrite=True)


async def test_a_run_whose_record_has_a_copy_of_its_vtable_is_reused(
    monkeypatch, behavior, tmp_path
):
    custom = tmp_path / "Vtable.mine"
    custom.write_text("my Vtable\n")
    request = request_of(tmp_path, vtable=str(custom))
    installed(request["wps_dir"])
    calls = stand_in_ungrib(monkeypatch, behavior)
    await behavior.run_ungrib(request)
    record = Path(request["run_dir"]) / "ungrib.json"
    kept = json.loads(record.read_text())
    kept["vtable"]["copy"] = str(Path(request["run_dir"]) / "Vtable.Vtable.mine")
    record.write_text(json.dumps(kept))
    assert (await behavior.run_ungrib(request))["reused"] is True
    assert len(calls) == 1


async def test_wps_is_built_first_if_it_is_not(monkeypatch, behavior, tmp_path):
    request = request_of(tmp_path)
    builds = stand_in_builds(monkeypatch, behavior, request["wps_dir"])
    stand_in_ungrib(monkeypatch, behavior)
    await behavior.run_ungrib(request)
    assert [call[0] for call in builds] == ["download", "build"]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"colour": "red"}, "Unknown request keys: colour"),
        ({"input_data": None}, "input_data must be a non-empty path"),
        ({"run_dir": ""}, "run_dir must be a non-empty path"),
        ({"wps_dir": 3}, "wps_dir must be a non-empty path"),
        ({"vtable": "/no/such/Vtable"}, "There is no Vtable at /no/such/Vtable"),
    ],
)
async def test_a_request_that_is_wrong_is_refused(
    monkeypatch, behavior, tmp_path, changes, message
):
    calls = stand_in_ungrib(monkeypatch, behavior)
    with pytest.raises(ValueError, match=message):
        await behavior.run_ungrib(request_of(tmp_path, **changes))
    assert calls == []


async def test_requests_that_are_not_ones_are_refused(behavior):
    with pytest.raises(ValueError, match="The request must be a dict, got list"):
        await behavior.run_ungrib([])
    with pytest.raises(ValueError, match="overwrite must be True or False"):
        await behavior.run_ungrib({}, overwrite="yes")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"valid_time": "2024-06-01T18:30:00Z"}, "ungrib reads files whole hours"),
        ({"cycle": "June 1"}, "its cycle, 'June 1', is not YYYYMMDDHH"),
    ],
)
async def test_input_data_ungrib_cannot_read_is_refused_before_wps_is_built(
    monkeypatch, behavior, tmp_path, change, message
):
    request = request_of(tmp_path)
    path = Path(request["input_data"])
    manifest = json.loads(path.read_text())
    if "valid_time" in change:
        manifest["files"][1].update(change)
    else:
        manifest.update(change)
    path.write_text(json.dumps(manifest))
    builds = stand_in_builds(monkeypatch, behavior, request["wps_dir"])
    calls = stand_in_ungrib(monkeypatch, behavior)
    with pytest.raises(ValueError, match=message):
        await behavior.run_ungrib(request)
    assert builds == [] and calls == []


async def test_a_record_that_is_not_one_is_run_again(monkeypatch, behavior, tmp_path):
    request = request_of(tmp_path)
    installed(request["wps_dir"])
    calls = stand_in_ungrib(monkeypatch, behavior)
    made = await behavior.run_ungrib(request)
    record = Path(request["run_dir"]) / "ungrib.json"
    kept = {key: made[key] for key in json.loads(record.read_text())}
    for broken in ("{not json", "[]", json.dumps({**kept, "outputs": ["FILE"]})):
        record.write_text(broken)
        assert (await behavior.run_ungrib(request))["reused"] is False
    assert len(calls) == 4


async def test_input_data_that_is_not_all_there_is_refused(
    monkeypatch, behavior, tmp_path
):
    request = request_of(tmp_path)
    os.remove(json.loads(Path(request["input_data"]).read_text())["files"][1]["path"])
    with pytest.raises(
        ValueError, match="1 of the GRIB files .* are not there, such as"
    ):
        await behavior.run_ungrib(request)


async def test_a_source_wps_has_no_vtable_for_needs_one(behavior, tmp_path):
    request = request_of(tmp_path)
    request["input_data"] = str(input_data(tmp_path, source="NAM", grid="awphys"))
    with pytest.raises(ValueError, match="WPS has no Vtable known for NAM awphys"):
        await behavior.run_ungrib(request)


async def test_a_vtable_this_wps_lacks_is_refused(monkeypatch, behavior, tmp_path):
    request = request_of(tmp_path)
    request["input_data"] = str(input_data(tmp_path, source="RAP", grid="awip32"))
    installed(request["wps_dir"])
    stand_in_ungrib(monkeypatch, behavior)
    with pytest.raises(
        ValueError, match="WPS 4.7.0 has no Vtable.RAP.pressure.ncep in"
    ):
        await behavior.run_ungrib(request)


async def test_a_run_dir_of_something_else_is_not_replaced(
    monkeypatch, behavior, tmp_path
):
    request = request_of(tmp_path)
    run = Path(request["run_dir"])
    run.mkdir(parents=True)
    (run / "notes.txt").write_text("mine")
    calls = stand_in_ungrib(monkeypatch, behavior)
    with pytest.raises(
        FileExistsError, match="holds something that is not a run of ungrib"
    ):
        await behavior.run_ungrib(request)
    (run / "notes.txt").unlink()
    run.rmdir()
    run.write_text("a file")
    with pytest.raises(FileExistsError):
        await behavior.run_ungrib(request)
    assert calls == []
    # An empty one is fine
    run.unlink()
    run.mkdir()
    installed(request["wps_dir"])
    await behavior.run_ungrib(request)
    assert len(calls) == 1


async def test_running_ungrib_needs_compute(monkeypatch, behavior, tmp_path):
    calls = stand_in_ungrib(monkeypatch, behavior)
    monkeypatch.setattr(
        _WPSBehavior, "_configured_resources", staticmethod(lambda: {"service"})
    )
    with pytest.raises(
        RuntimeError, match="Running ungrib needs the resource 'compute'"
    ):
        await behavior.run_ungrib(request_of(tmp_path))
    assert calls == []


async def test_an_ungrib_that_fails_is_reported(monkeypatch, behavior, tmp_path):
    request = request_of(tmp_path)
    installed(request["wps_dir"])
    stand_in_ungrib(monkeypatch, behavior, answer={"error": "ungrib made no FILE:x"})
    with pytest.raises(
        RuntimeError, match="Running ungrib failed: ungrib made no FILE:x"
    ):
        await behavior.run_ungrib(request)
    stand_in_ungrib(monkeypatch, behavior, error=OSError("worker lost"))
    with pytest.raises(RuntimeError, match="Running ungrib failed: worker lost"):
        await behavior.run_ungrib(request)


# The task, with uwtools' driver stood in


def intermediate(path, *names):
    """Write an intermediate file with fields of these names, as ungrib does."""

    def record(body):
        return struct.pack(">i", len(body)) + body + struct.pack(">i", len(body))

    parts = []
    for name in names:
        header = struct.pack(
            ">24sf32s9s25s46sfiii",
            b"2024",
            0.0,
            b"",
            name.encode(),
            b"",
            b"",
            1.0,
            1,
            1,
            0,
        )
        parts += [
            record(struct.pack(">i", 5)),
            record(header),
            record(b"proj"),
            record(b"wind"),
            record(b"data"),
        ]
    Path(path).write_bytes(b"".join(parts))


class FakeUngrib:
    """Stand in for uwtools' Ungrib driver, which writes what a run would."""

    runs = []
    outputs = ("FILE:2024-06-01_12", "FILE:2024-06-01_18")
    done = True

    def __init__(self, cycle, config):
        self.cycle, self.config = cycle, config

    def run(self):
        FakeUngrib.runs.append((self.cycle, self.config))
        rundir = Path(self.config["ungrib"]["rundir"])
        for name in FakeUngrib.outputs:
            intermediate(rundir / name, "TT", "PSFC")
        (rundir / "Vtable").symlink_to(self.config["ungrib"]["vtable"])
        (rundir / "ungrib.log").write_text("Ungrib log\nthe end of it")
        if FakeUngrib.done:
            (rundir / "runscript.ungrib.done").write_text("")


@pytest.fixture
def fake_uwtools(monkeypatch):
    import uwtools.api.ungrib

    FakeUngrib.runs = []
    FakeUngrib.outputs = ("FILE:2024-06-01_12", "FILE:2024-06-01_18")
    FakeUngrib.done = True
    monkeypatch.setattr(uwtools.api.ungrib, "Ungrib", FakeUngrib)
    return FakeUngrib


def task_arguments(tmp_path, vtable=None):
    run_dir = tmp_path / "2024060112" / "ungrib"
    config = {
        "ungrib": {"execution": {"executable": "/u"}, "vtable": "/wps/Vtable.GFS"}
    }
    record = {
        "vtable": {"name": "Vtable.GFS"},
        "outputs": [
            {
                "path": str(run_dir / "FILE:2024-06-01_12"),
                "valid_time": "2024-06-01T12:00:00Z",
            },
            {
                "path": str(run_dir / "FILE:2024-06-01_18"),
                "valid_time": "2024-06-01T18:00:00Z",
            },
        ],
    }
    return config, "2024060112", str(run_dir), vtable, record


def test_the_task_runs_ungrib_beside_the_run_dir(fake_uwtools, behavior, tmp_path):
    args = task_arguments(tmp_path)
    record = _WPSBehavior._run_ungrib.func(behavior, *args)
    ((cycle, config),) = fake_uwtools.runs
    assert cycle.strftime("%Y%m%d%H") == "2024060112"
    rundir = Path(config["ungrib"]["rundir"])
    assert rundir.parent == tmp_path / "2024060112"
    assert rundir.name.startswith(".ungrib.new-")
    run = tmp_path / "2024060112" / "ungrib"
    assert sorted(os.listdir(tmp_path / "2024060112")) == ["ungrib"]
    assert record["outputs"][0]["fields"] == {"TT": [1.0], "PSFC": [1.0]}
    assert json.loads((run / "ungrib.json").read_text()) == record
    assert (run / "FILE:2024-06-01_18").is_file()


def test_the_task_replaces_an_earlier_run(fake_uwtools, behavior, tmp_path):
    args = task_arguments(tmp_path)
    run = Path(args[2])
    run.mkdir(parents=True)
    (run / "old").write_text("from before")
    _WPSBehavior._run_ungrib.func(behavior, *args)
    assert not (run / "old").exists() and (run / "ungrib.json").is_file()
    assert sorted(os.listdir(run.parent)) == ["ungrib"]


def test_a_run_that_cannot_take_the_run_dir_s_place_leaves_the_earlier_one(
    monkeypatch, fake_uwtools, behavior, tmp_path
):
    args = task_arguments(tmp_path)
    run = Path(args[2])
    run.mkdir(parents=True)
    (run / "old").write_text("from before")
    rename = Path.rename

    def fail_into_place(self, target):
        if self.name.startswith(".ungrib.new-") and Path(target) == run:
            raise OSError("no room")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", fail_into_place)
    answer = _WPSBehavior._run_ungrib.func(behavior, *args)
    assert answer == {"error": "OSError: no room"}
    assert (run / "old").read_text() == "from before"
    assert sorted(os.listdir(run.parent)) == ["ungrib"]


def test_the_task_copies_a_vtable_of_your_own(fake_uwtools, behavior, tmp_path):
    custom = tmp_path / "Vtable.mine"
    custom.write_text("my Vtable\n")
    args = task_arguments(tmp_path, str(custom))
    record = _WPSBehavior._run_ungrib.func(behavior, *args)
    run = Path(args[2])
    copy = run / "Vtable.Vtable.mine"
    assert copy.read_text() == "my Vtable\n"
    assert record["vtable"]["copy"] == str(copy)
    # The run's Vtable is a link to its copy, which moved with it
    assert os.readlink(run / "Vtable") == "Vtable.Vtable.mine"
    assert (run / "Vtable").read_text() == "my Vtable\n"


def test_a_run_that_makes_too_little_fails_and_leaves_nothing(
    fake_uwtools, behavior, tmp_path
):
    fake_uwtools.outputs = ("FILE:2024-06-01_12",)
    args = task_arguments(tmp_path)
    answer = _WPSBehavior._run_ungrib.func(behavior, *args)
    assert answer["error"].startswith(
        "ungrib made no FILE:2024-06-01_18. The end of its log:"
    )
    assert "the end of it" in answer["error"]
    assert os.listdir(tmp_path / "2024060112") == []
    # Or that is not done, with the end of its run's output if it has no log
    fake_uwtools.outputs = ("FILE:2024-06-01_12", "FILE:2024-06-01_18")
    fake_uwtools.done = False
    answer = _WPSBehavior._run_ungrib.func(behavior, *args)
    assert answer["error"].startswith("ungrib made no its done file")


def test_a_run_that_raises_is_an_error(monkeypatch, fake_uwtools, behavior, tmp_path):
    def fail(self):
        raise OSError("disk full")

    monkeypatch.setattr(FakeUngrib, "run", fail)
    answer = _WPSBehavior._run_ungrib.func(behavior, *task_arguments(tmp_path))
    assert answer == {"error": "OSError: disk full"}
    assert os.listdir(tmp_path / "2024060112") == []


def test_md5_of_a_file(tmp_path):
    path = tmp_path / "f"
    path.write_bytes(b"")
    assert _WPSBehavior._md5(str(path)) == "d41d8cd98f00b204e9800998ecf8427e"
