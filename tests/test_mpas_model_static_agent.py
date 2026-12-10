# SPDX-License-Identifier: Apache-2.0
"""Tests of the MPAS model agent's static fields, with its tasks stood in."""

import asyncio
import hashlib
import json
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest
from netCDF4 import Dataset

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


def test_the_expected_variables_follow_the_options():
    base = _static.expected_variables({})
    assert {"ter", "soilcomp", "soilcl4", "var2d", "oa4", "ol1"} <= set(base)
    assert "defc_a" not in base
    no_noahmp = _static.expected_variables(
        {"data_sources": {"config_noahmp_static": False}}
    )
    assert "soilcomp" not in no_noahmp and "var2d" in no_noahmp
    no_gwd = _static.expected_variables(
        {"preproc_stages": {"config_native_gwd_static": False}}
    )
    assert "var2d" not in no_gwd and "soilcomp" in no_gwd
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
    """Return a mesh directory with a grid, its graph and partitions for 4 and 8."""
    directory = tmp_path / "meshes" / "box"
    directory.mkdir(parents=True)
    (directory / "box.grid.nc").write_bytes(b"grid")
    (directory / "box.graph.info").write_text("graph")
    for ranks in (4, 8):
        (directory / f"box.graph.info.part.{ranks}").write_text("part")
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
        config, run_dir, record, record_path, moves, expected = args
        if error is None and answer is None:
            # What the task leaves when it succeeds
            for _, final in moves:
                Path(final).write_text("made")
            Path(record_path).write_text(json.dumps(record))
        return done_future(result=answer or record, error=error)

    monkeypatch.setattr(behavior, "_run_static", Mock(side_effect=task))
    seen["mpas"] = behavior.install_mpas
    seen["geog"] = behavior.install_geog
    return seen


async def test_static_fields_are_made_on_mpi(
    monkeypatch, behavior, mesh, request_for, tmp_path
):
    seen = stand_in(monkeypatch, behavior)
    request = request_for(ranks=4)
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
    config, run_dir, record, record_path, moves, expected = args
    assert kwargs["executor"] == ["mpi"]
    # All ranks on one node, unless the agent says how many go on each
    assert kwargs["chiltepin_task_geometry"] == {
        "num_nodes": 1,
        "num_ranks": 4,
        "ranks_per_node": 4,
    }
    assert run_dir == str(tmp_path / "run" / "static")
    assert record_path == str(mesh / "box.static.json")
    ((temp, final),) = moves
    assert final == str(mesh / "box.static.nc")
    assert Path(temp).parent == mesh
    assert Path(temp).name.startswith(".box.static.new-")
    assert Path(temp).name.endswith(".nc")
    run = config["mpas_init"]
    assert run["execution"]["executable"] == "/mpas/bin/mpas_init_atmosphere"
    assert run["streams"]["input"]["filename_template"] == str(mesh / "box.grid.nc")
    assert run["streams"]["output"]["filename_template"] == temp
    namelist = run["namelist"]["update_values"]
    assert namelist["nhyd_model"] == {"config_init_case": 7}
    assert namelist["data_sources"] == {
        "config_geog_data_path": f"{tmp_path / 'geog'}/"
    }
    assert namelist["preproc_stages"]["config_static_interp"] is True
    assert namelist["preproc_stages"]["config_native_gwd_static"] is True
    assert namelist["preproc_stages"]["config_met_interp"] is False
    assert namelist["decomposition"] == {
        "config_block_decomp_file_prefix": f"{mesh / 'box.graph.info'}.part."
    }
    assert "ter" in expected and "soilcl1" in expected
    assert record["mpas_version"] == "8.4.2"
    assert record["ranks"] == 4
    assert record["grid_md5"] == hashlib.md5(b"grid").hexdigest()
    assert record["ugwp_oro_data"] is None
    assert record["namelist"] == namelist


@pytest.mark.parametrize(
    ("per_node", "ranks", "geometry"),
    [
        (None, 1, (1, 1, 1)),
        (2, 4, (2, 4, 2)),
        (3, 4, (2, 4, 3)),
        (8, 4, (1, 4, 4)),
    ],
)
async def test_ranks_go_on_the_nodes_the_agent_says(
    monkeypatch, mesh, request_for, per_node, ranks, geometry
):
    monkeypatch.setattr(
        _ModelBehavior,
        "_configured_resources",
        staticmethod(lambda: {"service", "compute", "mpi"}),
    )
    behavior = _ModelBehavior(ranks_per_node=per_node)
    seen = stand_in(monkeypatch, behavior)
    await behavior.make_static(request_for(ranks=ranks))
    ((_, kwargs),) = seen["task"]
    nodes, total, each = geometry
    assert kwargs["chiltepin_task_geometry"] == {
        "num_nodes": nodes,
        "num_ranks": total,
        "ranks_per_node": each,
    }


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
    config, _, record, _, moves, expected = args
    assert [final for _, final in moves] == [
        str(mesh / "box.static.nc"),
        str(mesh / "box.ugwp_oro_data.nc"),
    ]
    streams = config["mpas_init"]["streams"]
    assert streams["ugwp_oro_data"]["filename_template"] == moves[1][0]
    assert "soilcomp" not in expected
    assert record["ugwp_oro_data"] == str(mesh / "box.ugwp_oro_data.nc")
    # One rank needs no partition
    assert kwargs["chiltepin_task_geometry"]["num_ranks"] == 1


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
    for name in ("box.graph.info",):
        (mesh / name).write_text("graph")
    result = await behavior.make_static(
        request_for(mesh=str(link / "box.grid.nc"), ranks=4)
    )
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
        ({"ranks": 0}, "ranks must be a positive integer"),
        ({"ranks": True}, "ranks must be a positive integer"),
        ({"ranks": "4"}, "ranks must be a positive integer"),
        ({"ranks": 3}, r"3 ranks need the mesh's partition .*part\.3.*partition_mesh"),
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
        (
            {"namelist": {"decomposition": {"config_block_decomp_file_prefix": "p"}}},
            "decomposition.config_block_decomp_file_prefix is set by the agent",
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
    """Stands in for uwtools' mpas_init driver, and writes what the step does."""

    runs = []
    behaviour = {}

    def __init__(self, cycle, config):
        self.cycle, self.config = cycle, config

    def provisioned_rundir(self):
        rundir = Path(self.config["mpas_init"]["rundir"])
        (rundir / "namelist.init_atmosphere").write_text("&nhyd_model\n/\n")
        return self

    def run(self):
        FakeInit.runs.append(self)
        rundir = Path(self.config["mpas_init"]["rundir"])
        how = FakeInit.behaviour
        (rundir / "log.init_atmosphere.0000.out").write_text("the log\nthe end of it")
        if not how.get("no_files"):
            for name, stream in self.config["mpas_init"]["streams"].items():
                if stream["type"] == "output":
                    names = how.get("variables", ["ter", "soilcl1", "var2d"])
                    with Dataset(stream["filename_template"], "w") as data:
                        data.createDimension("nCells", 2)
                        for variable in names:
                            data.createVariable(variable, "f4", ("nCells",))
        if how.get("done", True):
            (rundir / "runscript.mpas_init.done").write_text("")
        return Mock(ready=how.get("ready", True))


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
        "output": {"type": "output", "filename_template": str(mesh / ".s.new.nc")},
        "ugwp": {"type": "output", "filename_template": str(mesh / ".u.new.nc")},
        "input": {"type": "input", "filename_template": str(mesh / "a.grid.nc")},
    }
    config = {"mpas_init": {"execution": {}, "streams": streams}}
    moves = [
        [str(mesh / ".s.new.nc"), str(mesh / "s.nc")],
        [str(mesh / ".u.new.nc"), str(mesh / "u.nc")],
    ]
    record = {"ranks": 4}
    return (
        config,
        str(tmp_path / "run" / "static"),
        record,
        str(mesh / "s.json"),
        moves,
        ["ter", "soilcl1", "var2d"],
    )


def test_the_task_runs_the_step_beside_the_run_dir(fake_init, behavior, tmp_path):
    args = task_arguments(tmp_path)
    record = _ModelBehavior._run_static.func(behavior, *args)
    assert record == {"ranks": 4}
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
    assert sorted(path.name for path in meshes.iterdir()) == ["s.json", "s.nc", "u.nc"]
    assert json.loads((meshes / "s.json").read_text()) == record


def test_the_task_replaces_an_earlier_run(fake_init, behavior, tmp_path):
    args = task_arguments(tmp_path)
    run = Path(args[1])
    run.mkdir(parents=True)
    (run / "old").write_text("from before")
    _ModelBehavior._run_static.func(behavior, *args)
    assert sorted(path.name for path in run.iterdir()) == [
        "boundary",
        "log.init_atmosphere.0000.out",
        "namelist.init_atmosphere",
        "runscript.mpas_init.done",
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
    answer = _ModelBehavior._run_static.func(behavior, *args)
    assert answer == {"error": "OSError: cannot"}
    assert (run / "old").read_text() == "from before"
    assert sorted(path.name for path in run.parent.iterdir()) == ["static"]
    # The files were made and recorded before the run directory was swapped
    assert sorted(path.name for path in (tmp_path / "meshes").iterdir()) == [
        "s.json",
        "s.nc",
        "u.nc",
    ]


@pytest.mark.parametrize(
    ("how", "message"),
    [
        ({"done": False}, "init_atmosphere failed. The end of its log:\nthe log"),
        ({"ready": False}, "init_atmosphere failed"),
        ({"no_files": True}, "init_atmosphere made no output file"),
        ({"variables": ["ter"]}, "static file lacks soilcl1, var2d"),
    ],
)
def test_a_step_that_fails_leaves_nothing(fake_init, behavior, tmp_path, how, message):
    fake_init.behaviour = how
    args = task_arguments(tmp_path)
    answer = _ModelBehavior._run_static.func(behavior, *args)
    assert message in answer["error"]
    assert not (tmp_path / "run" / "static").exists()
    assert sorted(path.name for path in (tmp_path / "run").iterdir()) == []
    assert sorted(path.name for path in (tmp_path / "meshes").iterdir()) == []


def test_a_failed_run_keeps_the_earlier_one(fake_init, behavior, tmp_path):
    fake_init.behaviour = {"done": False}
    args = task_arguments(tmp_path)
    run = Path(args[1])
    run.mkdir(parents=True)
    (run / "old").write_text("from before")
    assert "error" in _ModelBehavior._run_static.func(behavior, *args)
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
