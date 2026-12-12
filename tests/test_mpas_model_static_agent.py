# SPDX-License-Identifier: Apache-2.0
"""Tests of the MPAS model agent's static fields, with its tasks stood in."""

import asyncio
import hashlib
import json
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from chiltepin.agents.mpas import _static
from chiltepin.agents.mpas.model import _ModelBehavior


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


# The helpers
def test_options_override_the_defaults_group_by_group():
    base = {"a": {"x": 1, "y": 2}, "b": {"z": 3}}
    merged = _static.merge(base, {"a": {"y": 5}, "c": {"w": 6}})
    assert merged == {"a": {"x": 1, "y": 5}, "b": {"z": 3}, "c": {"w": 6}}
    assert base == {"a": {"x": 1, "y": 2}, "b": {"z": 3}}


def test_optional_datasets_follow_the_options():
    assert _static.optional_datasets({}) == []
    assert _static.optional_datasets(
        {
            "data_sources": {
                "config_landuse_data": "MODIFIED_IGBP_MODIS_NOAH_15s",
                "config_soilcat_data": "BNU",
            },
            "preproc_stages": {"config_native_gwd_gsl_static": True},
        }
    ) == ["modis_landuse_20class_15s", "bnu_soiltype_top", "topo_ugwp"]
    assert (
        _static.optional_datasets(
            {
                "data_sources": {
                    "config_landuse_data": "USGS",
                    "config_soilcat_data": "STAS",
                }
            }
        )
        == []
    )


def test_the_options_choose_the_extra_file():
    assert _static.writes_ugwp({}) is False
    assert _static.writes_ugwp({"preproc_stages": {"config_native_gwd_gsl_static": 1}})


def test_the_configuration_has_the_streams(tmp_path):
    config = _static.config_of(
        {"g": {"o": 1}}, "/bin/init", "/m/a.grid.nc", "/m/s", None
    )
    run = config["mpas_init"]
    assert run["execution"] == {
        "executable": "/bin/init",
        "mpicmd": "$PARSL_MPI_PREFIX",
    }
    assert run["namelist"] == {"update_values": {"g": {"o": 1}}}
    assert run["streams"]["input"]["filename_template"] == "/m/a.grid.nc"
    assert run["streams"]["output"]["filename_template"] == "/m/s"
    assert run["streams"]["output"]["io_type"] == "pnetcdf,cdf5"
    assert set(run["streams"]) == {"input", "output"}
    with_ugwp = _static.config_of({}, "/bin/init", "/m/a.grid.nc", "/m/s", "/m/u")
    assert (
        with_ugwp["mpas_init"]["streams"]["ugwp_oro_data"]["filename_template"]
        == "/m/u"
    )


def test_the_tail_of_a_log(tmp_path):
    log = tmp_path / "log"
    log.write_text("x" * 5000 + "the end")
    assert _static.tail(str(log)).endswith("the end")
    assert len(_static.tail(str(log))) == 2000
    assert _static.tail(str(tmp_path / "none")) == ""


# The action
@pytest.fixture
def mesh(tmp_path):
    """Return a mesh directory with a grid."""
    directory = tmp_path / "meshes" / "box"
    directory.mkdir(parents=True)
    (directory / "box.grid.nc").write_bytes(b"grid")
    return directory


@pytest.fixture
def request_for(mesh, tmp_path):
    def build(**changes):
        return {
            "mesh": str(mesh / "box.grid.nc"),
            "mpas_dir": str(tmp_path / "mpas"),
            "geog_dir": str(tmp_path / "geog"),
            "run_dir": str(tmp_path / "run" / "static"),
            **changes,
        }

    return build


def stand_in(monkeypatch, behavior, answer=None, error=None):
    """Replace the installs and the task, and return what they were called with."""
    seen = {"task": []}
    programs = {"init_atmosphere": "/mpas/bin/mpas_init_atmosphere"}
    monkeypatch.setattr(behavior, "install_mpas", AsyncMock(return_value=programs))
    monkeypatch.setattr(
        behavior, "install_geog", AsyncMock(return_value={"datasets": []})
    )

    def task(*args, **kwargs):
        seen["task"].append((args, kwargs))
        config, run_dir, record = args
        if error is None and answer is None:
            # What the task leaves when it succeeds
            for stream in config["mpas_init"]["streams"].values():
                if stream["type"] == "output":
                    Path(stream["filename_template"]).write_text("made")
        return done_future(result=answer or record, error=error)

    monkeypatch.setattr(behavior, "_run_mpas", Mock(side_effect=task))
    seen["mpas"] = behavior.install_mpas
    seen["geog"] = behavior.install_geog
    return seen


async def test_static_fields_are_made_on_mpi(
    monkeypatch, behavior, mesh, request_for, tmp_path
):
    seen = stand_in(monkeypatch, behavior)
    request = request_for()
    result = await behavior.make_static(request)
    assert result == {
        "static": str(mesh / "box.static.nc"),
        "grid": str(mesh / "box.grid.nc"),
        "run_dir": str(tmp_path / "run" / "static"),
        "record": str(mesh / "box.static.json"),
        "reused": False,
    }
    seen["mpas"].assert_awaited_once_with(str(tmp_path / "mpas"))
    seen["geog"].assert_awaited_once_with(str(tmp_path / "geog"), [])
    ((args, kwargs),) = seen["task"]
    config, run_dir, record = args
    assert kwargs["executor"] == ["mpi"]
    # The step runs on one rank, as the MPAS user guide says
    assert kwargs["chiltepin_task_geometry"] == {
        "num_nodes": 1,
        "num_ranks": 1,
        "ranks_per_node": 1,
    }
    assert run_dir == str(tmp_path / "run" / "static")
    run = config["mpas_init"]
    assert run["execution"]["executable"] == "/mpas/bin/mpas_init_atmosphere"
    assert run["streams"]["input"]["filename_template"] == str(mesh / "box.grid.nc")
    assert run["streams"]["output"]["filename_template"] == str(mesh / "box.static.nc")
    assert set(run["streams"]) == {"input", "output"}
    namelist = run["namelist"]["update_values"]
    assert namelist["nhyd_model"] == {"config_init_case": 7}
    assert namelist["data_sources"] == {
        "config_geog_data_path": f"{tmp_path / 'geog'}/"
    }
    assert namelist["preproc_stages"]["config_static_interp"] is True
    assert namelist["preproc_stages"]["config_native_gwd_static"] is True
    assert namelist["preproc_stages"]["config_met_interp"] is False
    assert "decomposition" not in namelist
    assert record["mpas_version"] == "8.4.2"
    assert "ranks" not in record
    assert record["ugwp_oro_data"] is None
    assert record["grid_md5"] == hashlib.md5(b"grid").hexdigest()
    assert record["namelist"] == namelist


async def test_the_options_the_namelist_sets_choose_the_data_and_files(
    monkeypatch, behavior, mesh, request_for
):
    seen = stand_in(monkeypatch, behavior)
    namelist = {
        "data_sources": {"config_soilcat_data": "BNU", "config_noahmp_static": False},
        "preproc_stages": {"config_native_gwd_gsl_static": True},
    }
    result = await behavior.make_static(request_for(namelist=namelist))
    assert result["ugwp_oro_data"] == str(mesh / "box.ugwp_oro_data.nc")
    assert seen["geog"].await_args.args[1] == ["bnu_soiltype_top", "topo_ugwp"]
    ((args, kwargs),) = seen["task"]
    config, _, record = args
    streams = config["mpas_init"]["streams"]
    assert streams["output"]["filename_template"] == str(mesh / "box.static.nc")
    assert streams["ugwp_oro_data"]["filename_template"] == str(
        mesh / "box.ugwp_oro_data.nc"
    )
    assert record["ugwp_oro_data"] == str(mesh / "box.ugwp_oro_data.nc")


async def test_a_static_mesh_is_returned_as_made(behavior, mesh):
    (mesh / "box.static.nc").write_bytes(b"static")
    answer = await behavior.make_static({"mesh": str(mesh / "box.static.nc")})
    assert answer == {"static": str(mesh / "box.static.nc"), "reused": True}
    with pytest.raises(ValueError, match="There is no mesh at"):
        await behavior.make_static({"mesh": str(mesh / "none.static.nc")})


async def test_the_paths_are_not_resolved(monkeypatch, behavior, mesh, request_for):
    seen = stand_in(monkeypatch, behavior)
    link = mesh.parent / "link"
    link.symlink_to(mesh)
    result = await behavior.make_static(request_for(mesh=str(link / "box.grid.nc")))
    assert result["static"] == str(link / "box.static.nc")
    ((args, _),) = seen["task"]
    assert args[0]["mpas_init"]["streams"]["input"]["filename_template"] == str(
        link / "box.grid.nc"
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"mesh": "m/box.nc"}, "mesh must be a <name>.grid.nc"),
        ({"mesh": "/nowhere/box.grid.nc"}, "There is no mesh at"),
        ({"mesh": None}, "mesh must be a non-empty path"),
        ({"mpas_dir": ""}, "mpas_dir must be a non-empty path"),
        ({"geog_dir": None}, "geog_dir must be a non-empty path"),
        ({"run_dir": 3}, "run_dir must be a non-empty path"),
        ({"ranks": 4}, "Unknown request keys: ranks"),
        ({"namelist": []}, "namelist must be"),
        ({"namelist": {"g": 1}}, "namelist must be"),
        ({"namelist": {1: {}}}, "namelist must be"),
        ({"extra": 1}, "Unknown request keys: extra"),
        (
            {"namelist": {"data_sources": {"config_geog_data_path": "/x/"}}},
            "data_sources.config_geog_data_path is set by the agent",
        ),
        (
            {"namelist": {"nhyd_model": {"config_init_case": 8}}},
            "nhyd_model.config_init_case is set by the agent",
        ),
    ],
)
async def test_an_invalid_request_is_refused_before_any_work(
    monkeypatch, behavior, request_for, change, message
):
    seen = stand_in(monkeypatch, behavior)
    with pytest.raises(ValueError, match=message):
        await behavior.make_static(request_for(**change))
    seen["mpas"].assert_not_awaited()
    assert seen["task"] == []


async def test_the_arguments_must_be_valid(behavior, request_for):
    with pytest.raises(ValueError, match="overwrite must be True or False"):
        await behavior.make_static(request_for(), overwrite=1)
    with pytest.raises(ValueError, match="The request must be a dict, got list"):
        await behavior.make_static([])


async def test_a_mesh_in_a_very_long_path_is_refused(
    monkeypatch, behavior, tmp_path, request_for
):
    stand_in(monkeypatch, behavior)
    long = tmp_path / ("d" * 200) / ("e" * 200)
    long.mkdir(parents=True)
    (long / "box.grid.nc").write_bytes(b"grid")
    with pytest.raises(ValueError, match="path is too long for MPAS"):
        await behavior.make_static(request_for(mesh=str(long / "box.grid.nc")))


async def test_a_run_dir_with_other_things_is_not_replaced(
    monkeypatch, behavior, request_for, tmp_path
):
    seen = stand_in(monkeypatch, behavior)
    run = tmp_path / "run" / "static"
    run.mkdir(parents=True)
    # An empty directory is fine
    await behavior.make_static(request_for())
    (run / "mine").write_text("x")
    with pytest.raises(FileExistsError, match="not a run of this step"):
        await behavior.make_static(request_for(), overwrite=True)
    run.joinpath("mine").unlink()
    run.rmdir()
    run.write_text("a file")
    with pytest.raises(FileExistsError, match="not a run of this step"):
        await behavior.make_static(request_for(), overwrite=True)
    run.unlink()
    # A run of this step is replaced
    run.mkdir()
    (run / "static.json").write_text("{}")
    (run / "log").write_text("x")
    await behavior.make_static(request_for(), overwrite=True)
    assert len(seen["task"]) == 2


async def test_the_same_options_reuse_the_files(
    monkeypatch, behavior, mesh, request_for
):
    seen = stand_in(monkeypatch, behavior)
    first = await behavior.make_static(request_for())
    # Ranks and the run directory do not matter to the result
    again = await behavior.make_static(request_for(run_dir=str(mesh / "other")))
    assert first["reused"] is False and again["reused"] is True
    assert {**again, "reused": False, "run_dir": first["run_dir"]} == first
    assert again["run_dir"] == str(mesh / "other")
    assert len(seen["task"]) == 1
    assert seen["mpas"].await_count == 1
    # Made again when told to
    third = await behavior.make_static(request_for(), overwrite=True)
    assert third["reused"] is False and len(seen["task"]) == 2


@pytest.mark.parametrize(
    "change",
    [
        {"namelist": {"data_sources": {"config_soilcat_data": "BNU"}}},
        {"geog_dir": "elsewhere"},
    ],
)
async def test_other_options_do_not_reuse_the_files(
    monkeypatch, behavior, request_for, change, tmp_path
):
    stand_in(monkeypatch, behavior)
    await behavior.make_static(request_for())
    if "geog_dir" in change:
        change = {"geog_dir": str(tmp_path / "elsewhere")}
    with pytest.raises(FileExistsError, match=r"overwrite=True"):
        await behavior.make_static(request_for(**change))


async def test_a_changed_grid_or_version_is_not_reused(
    monkeypatch, behavior, mesh, request_for
):
    stand_in(monkeypatch, behavior)
    await behavior.make_static(request_for())
    # Another mesh of the same size is another mesh
    (mesh / "box.grid.nc").write_bytes(b"gred")
    with pytest.raises(FileExistsError):
        await behavior.make_static(request_for())
    (mesh / "box.grid.nc").write_bytes(b"grid")
    await behavior.make_static(request_for())
    behavior.mpas_version = "8.5.0"
    with pytest.raises(FileExistsError):
        await behavior.make_static(request_for())


@pytest.mark.parametrize("record", [None, "not json", "[]"])
async def test_files_without_a_matching_record_are_not_replaced(
    monkeypatch, behavior, mesh, request_for, record
):
    seen = stand_in(monkeypatch, behavior)
    (mesh / "box.static.nc").write_text("someone's")
    if record is not None:
        (mesh / "box.static.json").write_text(record)
    with pytest.raises(FileExistsError, match="does not record that this step made"):
        await behavior.make_static(request_for())
    assert seen["task"] == []
    await behavior.make_static(request_for(), overwrite=True)
    assert len(seen["task"]) == 1


async def test_reuse_needs_every_file_the_options_make(
    monkeypatch, behavior, mesh, request_for
):
    stand_in(monkeypatch, behavior)
    request = request_for(
        namelist={"preproc_stages": {"config_native_gwd_gsl_static": True}}
    )
    await behavior.make_static(request)
    (mesh / "box.ugwp_oro_data.nc").write_text("made")
    assert (await behavior.make_static(request))["reused"] is True
    (mesh / "box.ugwp_oro_data.nc").unlink()
    with pytest.raises(FileExistsError):
        await behavior.make_static(request)


async def test_making_static_fields_needs_the_resources(
    monkeypatch, behavior, request_for
):
    seen = stand_in(monkeypatch, behavior)
    monkeypatch.setattr(
        _ModelBehavior,
        "_configured_resources",
        staticmethod(lambda: {"service", "compute"}),
    )
    with pytest.raises(
        RuntimeError, match="Making static fields needs the resource 'mpi'"
    ):
        await behavior.make_static(request_for())
    seen["mpas"].assert_not_awaited()


@pytest.mark.parametrize(
    ("answer", "error", "message"),
    [
        (
            {"error": "init_atmosphere failed. The end of its log:\nboom"},
            None,
            "log:\nboom",
        ),
        (None, OSError("lost"), "Making static fields failed: lost"),
    ],
)
async def test_a_failed_step_is_reported(
    monkeypatch, behavior, request_for, answer, error, message
):
    stand_in(monkeypatch, behavior, answer=answer, error=error)
    with pytest.raises(RuntimeError, match=message):
        await behavior.make_static(request_for())


# The task
class FakeInit:
    """Stands in for uwtools' mpas_init driver, and writes what the step does.

    As in uwtools, ``run()`` provisions the run directory itself.
    """

    runs = []
    behaviour = {}

    def __init__(self, cycle, config):
        self.cycle, self.config = cycle, config

    def run(self):
        FakeInit.runs.append(self)
        rundir = Path(self.config["mpas_init"]["rundir"])
        (rundir / "namelist.init_atmosphere").write_text("&nhyd_model\n/\n")
        (rundir / "log.init_atmosphere.0000.out").write_text("the log\nthe end of it")
        ready = FakeInit.behaviour.get("ready", True)
        for rank in FakeInit.behaviour.get("errors", ()):
            (rundir / f"log.init_atmosphere.{rank:04d}.err").write_text(
                f"ERROR: rank {rank}: increase config_nfglevels"
            )
        if ready:
            for stream in self.config["mpas_init"]["streams"].values():
                if stream["type"] == "output":
                    # A relative name is in the run directory
                    (rundir / stream["filename_template"]).write_text("made")
        return Mock(ready=ready)


@pytest.fixture
def fake_init(monkeypatch):
    import uwtools.api.mpas_init

    FakeInit.runs = []
    FakeInit.behaviour = {}
    monkeypatch.setattr(uwtools.api.mpas_init, "MPASInit", FakeInit)
    return FakeInit


def task_arguments(tmp_path):
    mesh = tmp_path / "meshes"
    mesh.mkdir()
    streams = {
        "output": {"type": "output", "filename_template": str(mesh / "s.nc")},
        "ugwp": {"type": "output", "filename_template": str(mesh / "u.nc")},
        "input": {"type": "input", "filename_template": str(mesh / "a.grid.nc")},
    }
    config = {"mpas_init": {"execution": {}, "streams": streams}}
    record = {"step": "static"}
    return config, str(tmp_path / "run" / "static"), record


def test_the_task_runs_the_step_beside_the_run_dir(fake_init, behavior, tmp_path):
    args = task_arguments(tmp_path)
    record = _ModelBehavior._run_mpas.func(behavior, *args)
    assert record == {"step": "static"}
    (driver,) = fake_init.runs
    assert driver.cycle.year == 2000
    config = driver.config["mpas_init"]
    rundir = Path(config["rundir"])
    assert rundir.parent == tmp_path / "run" and rundir.name.startswith(".static.new-")
    # The driver's required boundary conditions are a placeholder
    boundary = config["boundary_conditions"]
    assert boundary["length"] == 0 and boundary["interval_hours"] == 1
    assert boundary["path"] == str(rundir / "boundary")
    run = tmp_path / "run" / "static"
    assert sorted(path.name for path in (tmp_path / "run").iterdir()) == ["static"]
    assert json.loads((run / "static.json").read_text()) == record
    assert (run / "boundary" / "FILE:2000-01-01_00").is_file()
    meshes = tmp_path / "meshes"
    assert sorted(path.name for path in meshes.iterdir()) == ["s.nc", "u.nc"]
    # The step wrote temporary files beside the final names
    streams = config["streams"]
    for stream, name in ((streams["output"], "s"), (streams["ugwp"], "u")):
        assert Path(stream["filename_template"]).parent == meshes
        assert Path(stream["filename_template"]).name.startswith(f".{name}.new-")
        assert Path(stream["filename_template"]).suffix == ".nc"
    assert streams["input"]["filename_template"] == str(meshes / "a.grid.nc")


def test_the_task_replaces_an_earlier_run(fake_init, behavior, tmp_path):
    args = task_arguments(tmp_path)
    run = Path(args[1])
    run.mkdir(parents=True)
    (run / "old").write_text("from before")
    _ModelBehavior._run_mpas.func(behavior, *args)
    assert sorted(path.name for path in run.iterdir()) == [
        "boundary",
        "log.init_atmosphere.0000.out",
        "namelist.init_atmosphere",
        "static.json",
    ]
    assert sorted(path.name for path in run.parent.iterdir()) == ["static"]


def test_the_task_puts_an_earlier_run_back_if_it_cannot_swap(
    fake_init, behavior, monkeypatch, tmp_path
):
    args = task_arguments(tmp_path)
    run = Path(args[1])
    run.mkdir(parents=True)
    (run / "old").write_text("from before")
    original = Path.rename

    def rename(self, target):
        if Path(target) == run and self.name.startswith(".static.new-"):
            raise OSError("cannot")
        return original(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    answer = _ModelBehavior._run_mpas.func(behavior, *args)
    assert answer == {"error": "OSError: cannot"}
    assert (run / "old").read_text() == "from before"
    assert sorted(path.name for path in run.parent.iterdir()) == ["static"]
    # The files were made before the run directory was swapped
    assert sorted(path.name for path in (tmp_path / "meshes").iterdir()) == [
        "s.nc",
        "u.nc",
    ]


def test_a_step_that_fails_leaves_nothing(fake_init, behavior, tmp_path):
    fake_init.behaviour = {"ready": False}
    args = task_arguments(tmp_path)
    answer = _ModelBehavior._run_mpas.func(behavior, *args)
    assert answer["error"].startswith(
        "init_atmosphere failed. The end of its log:\nthe log"
    )
    assert not (tmp_path / "run" / "static").exists()
    assert sorted(path.name for path in (tmp_path / "run").iterdir()) == []
    assert sorted(path.name for path in (tmp_path / "meshes").iterdir()) == []


@pytest.mark.parametrize(("ranks", "rank"), [((0, 2), 0), ((3, 1), 1)])
def test_a_failure_reports_the_errors_ranks_wrote(
    fake_init, behavior, tmp_path, ranks, rank
):
    """The error is in the .err files, which the first rank's log may lack."""
    fake_init.behaviour = {"ready": False, "errors": ranks}
    answer = _ModelBehavior._run_mpas.func(behavior, *task_arguments(tmp_path))
    assert answer["error"] == (
        "init_atmosphere failed. Its errors:\n"
        f"ERROR: rank {rank}: increase config_nfglevels"
    )


def test_a_failed_run_keeps_the_earlier_one(fake_init, behavior, tmp_path):
    fake_init.behaviour = {"ready": False}
    args = task_arguments(tmp_path)
    run = Path(args[1])
    run.mkdir(parents=True)
    (run / "old").write_text("from before")
    assert "error" in _ModelBehavior._run_mpas.func(behavior, *args)
    assert (run / "old").read_text() == "from before"


async def test_requests_for_one_mesh_wait_for_each_other(
    monkeypatch, behavior, request_for
):
    seen = stand_in(monkeypatch, behavior)
    results = await asyncio.gather(
        *[behavior.make_static(request_for()) for _ in range(3)]
    )
    assert sorted(result["reused"] for result in results) == [False, True, True]
    assert len(seen["task"]) == 1


def test_the_task_keeps_files_with_relative_names_in_the_run_dir(
    fake_init, behavior, tmp_path
):
    run = tmp_path / "run" / "ics"
    config = {
        "mpas_init": {
            "execution": {},
            "streams": {
                "input": {"type": "input", "filename_template": "/m/static.nc"},
                "output": {"type": "output", "filename_template": "init.nc"},
            },
            "boundary_conditions": {"path": "/u", "length": 0},
        }
    }
    record = {"step": "ics", "start": "2024-06-01T12:00:00"}
    assert _ModelBehavior._run_mpas.func(behavior, config, str(run), record) == record
    (driver,) = fake_init.runs
    assert driver.cycle.isoformat() == "2024-06-01T12:00:00"
    # The boundary conditions are the config's own, and the file is not renamed
    given = driver.config["mpas_init"]
    assert given["boundary_conditions"] == {"path": "/u", "length": 0}
    assert given["streams"]["output"]["filename_template"] == "init.nc"
    assert sorted(path.name for path in run.iterdir()) == [
        "ics.json",
        "init.nc",
        "log.init_atmosphere.0000.out",
        "namelist.init_atmosphere",
    ]
    assert sorted(path.name for path in run.parent.iterdir()) == ["ics"]
