# SPDX-License-Identifier: Apache-2.0
"""Tests of the MPAS model agent's initial and lateral boundary conditions."""

import asyncio
import json
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from chiltepin.agents.mpas.model import _ModelBehavior
from tests.test_mpas_initial import make_ungrib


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
def mesh(tmp_path):
    """Return a mesh directory with a static file, its graph's partitions for 4 and 8."""
    directory = tmp_path / "meshes" / "box"
    directory.mkdir(parents=True)
    (directory / "box.static.nc").write_bytes(b"static")
    for ranks in (4, 8):
        (directory / f"box.graph.info.part.{ranks}").write_text("part")
    return directory


@pytest.fixture
def ungrib(tmp_path):
    return make_ungrib(tmp_path / "data")


@pytest.fixture
def ics_request(mesh, ungrib, tmp_path):
    def build(**changes):
        return {
            "static": str(mesh / "box.static.nc"),
            "ungrib": str(ungrib),
            "mpas_dir": str(tmp_path / "mpas"),
            "run_dir": str(tmp_path / "run" / "ics"),
            **changes,
        }

    return build


@pytest.fixture
def lbcs_request(ungrib, tmp_path):
    def build(**changes):
        return {
            "ics": str(tmp_path / "run" / "ics"),
            "ungrib": str(ungrib),
            "mpas_dir": str(tmp_path / "mpas"),
            "run_dir": str(tmp_path / "run" / "lbcs"),
            **changes,
        }

    return build


def stand_in(monkeypatch, behavior, answer=None, error=None):
    """Replace the MPAS install and the task, which makes the files the config names."""
    seen = {"task": []}
    programs = {"init_atmosphere": "/mpas/bin/mpas_init_atmosphere"}
    monkeypatch.setattr(behavior, "install_mpas", AsyncMock(return_value=programs))

    def task(config, run_dir, record, **kwargs):
        seen["task"].append((config, run_dir, record, kwargs))
        if error is None and answer is None:
            # What the task leaves when it succeeds
            run = Path(run_dir)
            run.mkdir(parents=True, exist_ok=True)
            if record["step"] == "ics":
                (run / "init.nc").write_text("init")
            else:
                for name in record["lbcs"]:
                    Path(name).write_text("lbc")
            (run / f"{record['step']}.json").write_text(json.dumps(record))
        return done_future(result=answer or record, error=error)

    monkeypatch.setattr(behavior, "_run_init", Mock(side_effect=task))
    seen["mpas"] = behavior.install_mpas
    return seen


# Initial conditions
async def test_initial_conditions_are_made_on_mpi(
    monkeypatch, behavior, mesh, ungrib, ics_request, tmp_path
):
    seen = stand_in(monkeypatch, behavior)
    result = await behavior.make_ics(ics_request())
    run = tmp_path / "run" / "ics"
    assert result == {
        "init": str(run / "init.nc"),
        "static": str(mesh / "box.static.nc"),
        "run_dir": str(run),
        "record": str(run / "ics.json"),
        "reused": False,
    }
    seen["mpas"].assert_awaited_once_with(str(tmp_path / "mpas"))
    ((config, run_dir, record, kwargs),) = seen["task"]
    assert run_dir == str(run)
    assert kwargs["executor"] == ["mpi"]
    assert kwargs["chiltepin_task_geometry"] == {
        "num_nodes": 1,
        "num_ranks": 1,
        "ranks_per_node": 1,
    }
    run_config = config["mpas_init"]
    assert run_config["execution"] == {
        "executable": "/mpas/bin/mpas_init_atmosphere",
        "mpicmd": "$PARSL_MPI_PREFIX",
    }
    assert run_config["streams"]["input"]["filename_template"] == str(
        mesh / "box.static.nc"
    )
    assert run_config["streams"]["output"]["filename_template"] == "init.nc"
    # The first time of the intermediate files, which are linked from where they are
    assert run_config["boundary_conditions"] == {
        "interval_hours": 6,
        "length": 0,
        "offset": 0,
        "path": str(ungrib.parent),
    }
    namelist = run_config["namelist"]["update_values"]
    assert namelist["nhyd_model"] == {"config_init_case": 7}
    assert namelist["data_sources"] == {"config_met_prefix": "FILE"}
    assert namelist["decomposition"] == {
        "config_block_decomp_file_prefix": f"{mesh / 'box.graph.info'}.part."
    }
    assert record["step"] == "ics"
    assert record["start"] == "2024-06-01T12:00:00"
    assert record["mpas_version"] == "8.4.2"
    assert record["namelist"] == namelist
    assert record["ungrib"] == str(ungrib)
    assert len(record["static_md5"]) == len(record["ungrib_md5"]) == 32
    assert record["init"] == str(run / "init.nc")


@pytest.mark.parametrize(
    ("per_node", "ranks", "geometry"),
    [(None, 1, (1, 1, 1)), (2, 4, (2, 4, 2)), (3, 4, (2, 4, 3)), (8, 4, (1, 4, 4))],
)
async def test_ranks_go_on_the_nodes_the_agent_says(
    monkeypatch, mesh, ics_request, per_node, ranks, geometry
):
    monkeypatch.setattr(
        _ModelBehavior,
        "_configured_resources",
        staticmethod(lambda: {"service", "compute", "mpi"}),
    )
    behavior = _ModelBehavior(ranks_per_node=per_node)
    seen = stand_in(monkeypatch, behavior)
    await behavior.make_ics(ics_request(ranks=ranks))
    ((_, _, _, kwargs),) = seen["task"]
    nodes, total, each = geometry
    assert kwargs["chiltepin_task_geometry"] == {
        "num_nodes": nodes,
        "num_ranks": total,
        "ranks_per_node": each,
    }


async def test_options_override_the_namelist(monkeypatch, behavior, ics_request):
    seen = stand_in(monkeypatch, behavior)
    await behavior.make_ics(
        ics_request(
            namelist={
                "dimensions": {"config_nfglevels": 60},
                "vertical_grid": {"config_blend_bdy_terrain": True},
            }
        )
    )
    ((config, _, _, _),) = seen["task"]
    namelist = config["mpas_init"]["namelist"]["update_values"]
    assert namelist["dimensions"]["config_nfglevels"] == 60
    assert namelist["dimensions"]["config_nvertlevels"] == 55
    assert namelist["vertical_grid"] == {"config_blend_bdy_terrain": True}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"static": None}, "static must be a non-empty path"),
        (
            {"static": "/nowhere/box.static.nc"},
            "static must be a <name>.static.nc file",
        ),
        ({"static": "box.grid.nc"}, "static must be a <name>.static.nc file"),
        ({"mpas_dir": ""}, "mpas_dir must be a non-empty path"),
        ({"run_dir": 3}, "run_dir must be a non-empty path"),
        ({"ungrib": None}, "ungrib must be a non-empty path"),
        ({"ungrib": "/nowhere/ungrib.json"}, "There is no ungrib record"),
        ({"ranks": 0}, "ranks must be a positive integer"),
        ({"ranks": True}, "ranks must be a positive integer"),
        ({"ranks": "4"}, "ranks must be a positive integer"),
        ({"ranks": 3}, r"3 ranks need the mesh's partition .*part\.3.*partition_mesh"),
        ({"namelist": []}, "namelist must be"),
        ({"extra": 1}, "Unknown request keys: extra"),
        (
            {"namelist": {"nhyd_model": {"config_init_case": 8}}},
            "nhyd_model.config_init_case is set by the agent",
        ),
        (
            {"namelist": {"data_sources": {"config_met_prefix": "X"}}},
            "data_sources.config_met_prefix is set by the agent",
        ),
        (
            {"namelist": {"decomposition": {"config_block_decomp_file_prefix": "p"}}},
            "decomposition.config_block_decomp_file_prefix is set by the agent",
        ),
    ],
)
async def test_an_invalid_request_is_refused_before_any_work(
    monkeypatch, behavior, ics_request, change, message
):
    seen = stand_in(monkeypatch, behavior)
    request = ics_request(**change)
    with pytest.raises(ValueError, match=message):
        await behavior.make_ics(request)
    seen["mpas"].assert_not_awaited()
    assert seen["task"] == []


async def test_the_arguments_must_be_valid(behavior, ics_request):
    with pytest.raises(ValueError, match="overwrite must be True or False"):
        await behavior.make_ics(ics_request(), overwrite=1)
    with pytest.raises(ValueError, match="The request must be a dict, got list"):
        await behavior.make_lbcs([])


async def test_data_of_other_sources_is_refused(
    monkeypatch, behavior, ics_request, tmp_path
):
    seen = stand_in(monkeypatch, behavior)
    record = make_ungrib(tmp_path / "rap", source="RAP")
    with pytest.raises(ValueError, match="for GFS data only, not RAP"):
        await behavior.make_ics(ics_request(ungrib=str(record)))
    assert seen["task"] == []


async def test_a_long_path_is_refused(monkeypatch, behavior, ics_request, tmp_path):
    stand_in(monkeypatch, behavior)
    long = tmp_path / ("d" * 200) / ("e" * 200)
    long.mkdir(parents=True)
    (long / "box.static.nc").write_bytes(b"static")
    with pytest.raises(ValueError, match="A path is too long for MPAS"):
        await behavior.make_ics(ics_request(static=str(long / "box.static.nc")))


async def test_a_run_dir_with_other_things_is_not_replaced(
    monkeypatch, behavior, ics_request, tmp_path
):
    seen = stand_in(monkeypatch, behavior)
    run = tmp_path / "run" / "ics"
    run.mkdir(parents=True)
    (run / "mine").write_text("x")
    with pytest.raises(FileExistsError, match="not a run of this step"):
        await behavior.make_ics(ics_request())
    (run / "mine").unlink()
    run.rmdir()
    run.write_text("a file")
    with pytest.raises(FileExistsError, match="not a run of this step"):
        await behavior.make_ics(ics_request())
    run.unlink()
    # An empty directory is fine
    run.mkdir()
    await behavior.make_ics(ics_request())
    assert len(seen["task"]) == 1


async def test_the_same_request_reuses_the_run(
    monkeypatch, behavior, mesh, ics_request
):
    seen = stand_in(monkeypatch, behavior)
    first = await behavior.make_ics(ics_request())
    again = await behavior.make_ics(ics_request())
    assert first["reused"] is False and again["reused"] is True
    assert {**again, "reused": False} == first
    assert len(seen["task"]) == 1
    assert seen["mpas"].await_count == 1
    # Made again when told to
    third = await behavior.make_ics(ics_request(), overwrite=True)
    assert third["reused"] is False and len(seen["task"]) == 2


async def test_other_options_or_files_make_the_run_again(
    monkeypatch, behavior, mesh, ics_request, ungrib
):
    seen = stand_in(monkeypatch, behavior)
    await behavior.make_ics(ics_request())
    await behavior.make_ics(
        ics_request(namelist={"dimensions": {"config_nfglevels": 60}})
    )
    assert len(seen["task"]) == 2
    (mesh / "box.static.nc").write_bytes(b"another")
    await behavior.make_ics(
        ics_request(namelist={"dimensions": {"config_nfglevels": 60}})
    )
    assert len(seen["task"]) == 3
    make_ungrib(
        ungrib.parent.parent, times=("2024-06-01T12:00:00Z", "2024-06-02T00:00:00Z")
    )
    await behavior.make_ics(
        ics_request(namelist={"dimensions": {"config_nfglevels": 60}})
    )
    assert len(seen["task"]) == 4
    behavior.mpas_version = "8.5.0"
    await behavior.make_ics(
        ics_request(namelist={"dimensions": {"config_nfglevels": 60}})
    )
    assert len(seen["task"]) == 5


@pytest.mark.parametrize("record", [None, "not json", "[]", '{"step": "ics"}'])
async def test_a_run_without_a_matching_record_is_made_again(
    monkeypatch, behavior, ics_request, tmp_path, record
):
    seen = stand_in(monkeypatch, behavior)
    await behavior.make_ics(ics_request())
    record_path = tmp_path / "run" / "ics" / "ics.json"
    if record is None:
        record_path.unlink()
        (tmp_path / "run" / "ics" / "extra").write_text("x")
        # A directory that is not a run of the step is not replaced
        with pytest.raises(FileExistsError):
            await behavior.make_ics(ics_request())
        return
    record_path.write_text(record)
    await behavior.make_ics(ics_request())
    assert len(seen["task"]) == 2


async def test_a_run_missing_its_file_is_made_again(
    monkeypatch, behavior, ics_request, tmp_path
):
    seen = stand_in(monkeypatch, behavior)
    await behavior.make_ics(ics_request())
    (tmp_path / "run" / "ics" / "init.nc").unlink()
    await behavior.make_ics(ics_request())
    assert len(seen["task"]) == 2


async def test_requests_for_one_run_wait_for_each_other(
    monkeypatch, behavior, ics_request
):
    seen = stand_in(monkeypatch, behavior)
    results = await asyncio.gather(
        *[behavior.make_ics(ics_request()) for _ in range(3)]
    )
    assert sorted(result["reused"] for result in results) == [False, True, True]
    assert len(seen["task"]) == 1


async def test_making_conditions_needs_the_resources(
    monkeypatch, behavior, ics_request
):
    seen = stand_in(monkeypatch, behavior)
    monkeypatch.setattr(
        _ModelBehavior,
        "_configured_resources",
        staticmethod(lambda: {"service", "compute"}),
    )
    with pytest.raises(
        RuntimeError, match="Making initial conditions needs the resource 'mpi'"
    ):
        await behavior.make_ics(ics_request())
    seen["mpas"].assert_not_awaited()


@pytest.mark.parametrize(
    ("answer", "error", "message"),
    [
        (
            {"error": "init_atmosphere failed. The end of its log:\nboom"},
            None,
            "Making initial conditions failed: init_atmosphere failed.*log:\nboom",
        ),
        (None, OSError("lost"), "Making initial conditions failed: lost"),
    ],
)
async def test_a_failed_step_is_reported(
    monkeypatch, behavior, ics_request, answer, error, message
):
    stand_in(monkeypatch, behavior, answer=answer, error=error)
    with pytest.raises(RuntimeError, match=message):
        await behavior.make_ics(ics_request())


# Lateral boundary conditions
async def test_boundary_conditions_are_made_from_the_initial_conditions(
    monkeypatch, behavior, mesh, ungrib, ics_request, lbcs_request, tmp_path
):
    seen = stand_in(monkeypatch, behavior)
    await behavior.make_ics(
        ics_request(
            namelist={
                "dimensions": {"config_nvertlevels": 60},
                "data_sources": {"config_use_spechumd": True},
            }
        )
    )
    result = await behavior.make_lbcs(lbcs_request(ranks=4))
    run = tmp_path / "run" / "lbcs"
    assert result == {
        "lbcs": [
            str(run / "lbc.2024-06-01_12.00.00.nc"),
            str(run / "lbc.2024-06-01_18.00.00.nc"),
        ],
        "ics": str(tmp_path / "run" / "ics" / "init.nc"),
        "run_dir": str(run),
        "record": str(run / "lbcs.json"),
        "reused": False,
    }
    ics_task, lbcs_task = seen["task"]
    config, run_dir, record, kwargs = lbcs_task
    assert run_dir == str(run)
    assert kwargs["chiltepin_task_geometry"]["num_ranks"] == 4
    run_config = config["mpas_init"]
    assert run_config["streams"]["input"]["filename_template"] == str(
        tmp_path / "run" / "ics" / "init.nc"
    )
    assert run_config["streams"]["lbc"]["output_interval"] == "6:00:00"
    assert run_config["boundary_conditions"] == {
        "interval_hours": 6,
        "length": 6,
        "offset": 0,
        "path": str(ungrib.parent),
    }
    # The vertical levels and the moisture variable are those of the initial conditions
    assert run_config["namelist"]["update_values"] == {
        "nhyd_model": {"config_init_case": 9},
        "dimensions": {
            "config_nvertlevels": 60,
            "config_nfglevels": 38,
            "config_nfgsoillevels": 4,
        },
        "data_sources": {
            "config_met_prefix": "FILE",
            "config_use_spechumd": True,
            "config_fg_interval": 21600,
        },
        "decomposition": {
            "config_block_decomp_file_prefix": f"{mesh / 'box.graph.info'}.part."
        },
    }
    assert record["step"] == "lbcs"
    assert record["start"] == "2024-06-01T12:00:00"
    assert record["ics"] == str(tmp_path / "run" / "ics")
    assert record["lbcs"] == result["lbcs"]
    assert len(record["ics_md5"]) == 32


async def test_boundary_conditions_are_reused_unless_something_changed(
    monkeypatch, behavior, ics_request, lbcs_request
):
    seen = stand_in(monkeypatch, behavior)
    await behavior.make_ics(ics_request())
    first = await behavior.make_lbcs(lbcs_request())
    again = await behavior.make_lbcs(lbcs_request())
    assert first["reused"] is False and again["reused"] is True
    assert len(seen["task"]) == 2
    await behavior.make_lbcs(lbcs_request(), overwrite=True)
    assert len(seen["task"]) == 3
    await behavior.make_lbcs(
        lbcs_request(namelist={"dimensions": {"config_nfglevels": 60}})
    )
    assert len(seen["task"]) == 4
    # New initial conditions make new boundary conditions
    await behavior.make_ics(
        ics_request(namelist={"dimensions": {"config_nfglevels": 50}})
    )
    await behavior.make_lbcs(
        lbcs_request(namelist={"dimensions": {"config_nfglevels": 60}})
    )
    assert len(seen["task"]) == 6


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"ics": None}, "ics must be a non-empty path"),
        (
            {"namelist": {"dimensions": {"config_nvertlevels": 70}}},
            "dimensions.config_nvertlevels is set by the agent",
        ),
        (
            {"namelist": {"data_sources": {"config_fg_interval": 1}}},
            "data_sources.config_fg_interval is set by the agent",
        ),
        ({"extra": 1}, "Unknown request keys: extra"),
        ({"ranks": 3}, "3 ranks need the mesh's partition"),
        ({"ungrib": "/nowhere/ungrib.json"}, "There is no ungrib record"),
    ],
)
async def test_an_invalid_boundary_request_is_refused_before_any_work(
    monkeypatch, behavior, ics_request, lbcs_request, change, message
):
    seen = stand_in(monkeypatch, behavior)
    await behavior.make_ics(ics_request())
    with pytest.raises(ValueError, match=message):
        await behavior.make_lbcs(lbcs_request(**change))
    assert len(seen["task"]) == 1


async def test_boundary_conditions_need_initial_conditions(
    monkeypatch, behavior, ics_request, lbcs_request, tmp_path
):
    seen = stand_in(monkeypatch, behavior)
    with pytest.raises(ValueError, match="has no run of make_ics"):
        await behavior.make_lbcs(lbcs_request())
    ics = tmp_path / "run" / "ics"
    await behavior.make_ics(ics_request())
    (ics / "init.nc").unlink()
    with pytest.raises(ValueError, match="initial conditions in .* are missing"):
        await behavior.make_lbcs(lbcs_request())
    await behavior.make_ics(ics_request())
    behavior.mpas_version = "8.5.0"
    with pytest.raises(ValueError, match="made with MPAS 8.4.2, not 8.5.0"):
        await behavior.make_lbcs(lbcs_request())
    (ics / "ics.json").write_text("{}")
    with pytest.raises(ValueError, match="has no run of make_ics"):
        await behavior.make_lbcs(lbcs_request())
    assert len(seen["task"]) == 2


async def test_the_ungrib_record_must_fit_the_initial_conditions(
    monkeypatch, behavior, ics_request, lbcs_request, tmp_path
):
    stand_in(monkeypatch, behavior)
    await behavior.make_ics(ics_request())
    one = make_ungrib(tmp_path / "one", times=("2024-06-01T12:00:00Z",))
    with pytest.raises(ValueError, match="must start at 2024-06-01T12:00:00"):
        await behavior.make_lbcs(lbcs_request(ungrib=str(one)))
    later = make_ungrib(
        tmp_path / "later", times=("2024-06-01T18:00:00Z", "2024-06-02T00:00:00Z")
    )
    with pytest.raises(ValueError, match="have a later time, but it has 2 from"):
        await behavior.make_lbcs(lbcs_request(ungrib=str(later)))


async def test_boundary_conditions_cover_all_the_times_of_the_ungrib_record(
    monkeypatch, behavior, ics_request, lbcs_request, tmp_path
):
    seen = stand_in(monkeypatch, behavior)
    long = make_ungrib(
        tmp_path / "long",
        times=(
            "2024-06-01T12:00:00Z",
            "2024-06-01T18:00:00Z",
            "2024-06-02T00:00:00Z",
            "2024-06-02T06:00:00Z",
        ),
    )
    await behavior.make_ics(ics_request(ungrib=str(long)))
    result = await behavior.make_lbcs(lbcs_request(ungrib=str(long)))
    assert [Path(name).name for name in result["lbcs"]] == [
        "lbc.2024-06-01_12.00.00.nc",
        "lbc.2024-06-01_18.00.00.nc",
        "lbc.2024-06-02_00.00.00.nc",
        "lbc.2024-06-02_06.00.00.nc",
    ]
    assert seen["task"][-1][0]["mpas_init"]["boundary_conditions"]["length"] == 18


async def test_boundary_conditions_run_one_at_a_time_and_report_failures(
    monkeypatch, behavior, ics_request, lbcs_request
):
    seen = stand_in(monkeypatch, behavior)
    await behavior.make_ics(ics_request())
    results = await asyncio.gather(
        *[behavior.make_lbcs(lbcs_request()) for _ in range(3)]
    )
    assert sorted(result["reused"] for result in results) == [False, True, True]
    assert len(seen["task"]) == 2
    stand_in(monkeypatch, behavior, answer={"error": "init_atmosphere failed"})
    with pytest.raises(
        RuntimeError, match="Making lateral boundary conditions failed: init_atmosphere"
    ):
        await behavior.make_lbcs(lbcs_request(), overwrite=True)
