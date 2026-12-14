# SPDX-License-Identifier: Apache-2.0
"""Tests of the MPAS experiment agent, with the agents of its steps stood in."""

import asyncio
import json
import logging
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from chiltepin.agents.mpas import ExperimentAgent
from chiltepin.agents.mpas.experiment import _ExperimentBehavior


class Agents:
    """Stand-ins for the handles of the step agents, which record their calls."""

    def __init__(self, tmp_path, downloaded=False, fail=None, both=False, slow=()):
        self.calls = []
        self.events = []
        self.root = tmp_path / "experiment"
        self.fail = fail or {}
        self.downloaded = downloaded
        self.both = both
        self.slow = slow
        self.mesh_agent = self._agent(
            {"generate_mesh": self.generate_mesh, "partition_mesh": self.partition_mesh}
        )
        self.input_data_agent = self._agent({"fetch_input_data": self.fetch_input_data})
        self.wps_agent = self._agent({"run_ungrib": self.run_ungrib})
        self.model_agent = self._agent(
            {
                "make_static": self.make_static,
                "make_ics": self.make_ics,
                "make_lbcs": self.make_lbcs,
                "forecast": self.forecast,
            }
        )

    def _agent(self, actions):
        agent = type("Handle", (), {})()
        for name, action in actions.items():
            setattr(agent, name, AsyncMock(side_effect=self._recorded(name, action)))
        return agent

    def _recorded(self, name, action):
        async def call(*args):
            self.calls.append((name, args))
            self.events.append(f"{name} start")
            await asyncio.sleep(0.2 if name in self.slow else 0.01)
            if name in self.fail:
                raise self.fail[name]
            self.events.append(f"{name} end")
            return action(*args)

        return call

    def generate_mesh(self, request, mesh_data_dir):
        directory = Path(mesh_data_dir) / request["name"]
        kinds = (
            ("grid", "static")
            if self.both
            else ("static",)
            if self.downloaded
            else ("grid",)
        )
        made = {kind: str(directory / f"{request['name']}.{kind}.nc") for kind in kinds}
        return {**made, "graph": str(directory / f"{request['name']}.graph.info")}

    def partition_mesh(self, graph, ranks):
        return f"{graph}.part.{ranks}"

    def fetch_input_data(self, request):
        return {"complete": True}

    def run_ungrib(self, request):
        return {"record": str(Path(request["run_dir"]) / "ungrib.json")}

    def make_static(self, request):
        return {"static": request["mesh"].replace(".grid.nc", ".static.nc")}

    def make_ics(self, request):
        return {"run_dir": request["run_dir"], "init": "init.nc"}

    def make_lbcs(self, request):
        return {"run_dir": request["run_dir"]}

    def forecast(self, request):
        return {"run_dir": request["run_dir"], "history": ["history.nc"]}

    def behavior(self):
        return _ExperimentBehavior(
            self.mesh_agent, self.input_data_agent, self.wps_agent, self.model_agent
        )

    def request(self, name):
        (args,) = [args for called, args in self.calls if called == name]
        return args


REGION = {
    "resolution": "50km",
    "name": "box",
    "regional": {"project_hexes": {"center_lat": 40.0, "center_lon": -105.0}},
}


def spec_for(agents, **changes):
    spec = {
        "experiment": str(agents.root),
        "cycle": "2024060112",
        "mesh": REGION,
        "input_data": {"grid": "1p00", "stores": ["aws"]},
        "geog_dir": "/data/geog",
        "length_hours": 12,
        "ics_ranks": 2,
        "forecast_ranks": 8,
        **changes,
    }
    return {key: value for key, value in spec.items() if value is not None}


def test_the_agent_is_exported():
    import chiltepin.agents.mpas as mpas

    assert mpas.ExperimentAgent is ExperimentAgent
    assert not hasattr(mpas, "_ExperimentBehavior")


async def test_a_regional_experiment_runs_every_step(tmp_path):
    agents = Agents(tmp_path)
    result = await agents.behavior().run_experiment(spec_for(agents))
    root = agents.root
    cycle = root / "2024060112"
    order = [name for name, _ in agents.calls]
    assert set(order[:2]) == {"generate_mesh", "fetch_input_data"}
    assert order[-3:] == ["make_ics", "make_lbcs", "forecast"]
    mesh, mesh_data_dir = agents.request("generate_mesh")
    # Partitioned for the initial conditions, whose count the boundary
    # conditions share, and for the forecast
    assert mesh == {**REGION, "init_ranks": 2, "forecast_ranks": 8}
    assert "partition_mesh" not in order
    assert mesh_data_dir == str(root / "meshes")
    (data,) = agents.request("fetch_input_data")
    assert data == {
        "grid": "1p00",
        "stores": ["aws"],
        "yyyymmddhh": "2024060112",
        "ics_or_lbcs": "both",
        "output_path": str(root),
        "forecast_length": 12,
        "lbc_interval_hours": 6,
    }
    (static,) = agents.request("make_static")
    assert static == {
        "mesh": str(root / "meshes" / "box" / "box.grid.nc"),
        "mpas_dir": str(root / "tools" / "mpas"),
        "geog_dir": "/data/geog",
        "run_dir": str(root / "meshes" / "box" / "static"),
    }
    (ungrib,) = agents.request("run_ungrib")
    assert ungrib == {
        "input_data": str(cycle / "input_data.json"),
        "run_dir": str(cycle / "ungrib"),
        "wps_dir": str(root / "tools" / "wps"),
    }
    (ics,) = agents.request("make_ics")
    assert ics == {
        "static": str(root / "meshes" / "box" / "box.static.nc"),
        "ungrib": str(cycle / "ungrib" / "ungrib.json"),
        "mpas_dir": str(root / "tools" / "mpas"),
        "run_dir": str(cycle / "make_ics"),
        "ranks": 2,
    }
    (lbcs,) = agents.request("make_lbcs")
    assert lbcs == {
        "ics": str(cycle / "make_ics"),
        "ungrib": str(cycle / "ungrib" / "ungrib.json"),
        "mpas_dir": str(root / "tools" / "mpas"),
        "run_dir": str(cycle / "make_lbcs"),
        "ranks": 2,
    }
    (forecast,) = agents.request("forecast")
    assert forecast == {
        "ics": str(cycle / "make_ics"),
        "lbcs": str(cycle / "make_lbcs"),
        "mpas_dir": str(root / "tools" / "mpas"),
        "run_dir": str(cycle / "forecast"),
        "length_hours": 12,
        "ranks": 8,
    }
    # The manifest records the spec and every step, with what it needs
    manifest = cycle / "experiment.json"
    assert result["manifest"] == str(manifest)
    assert result["log"] == str(cycle / "experiment.log")
    content = json.loads(manifest.read_text())
    assert {**content, "manifest": result["manifest"], "log": result["log"]} == result
    assert content["state"] == "done"
    assert content["spec"] == spec_for(agents)
    needs = {name: step["needs"] for name, step in content["steps"].items()}
    assert needs == {
        "mesh": [],
        "input_data": [],
        "static": ["mesh"],
        "ungrib": ["input_data"],
        "ics": ["static", "ungrib"],
        "lbcs": ["ics", "ungrib"],
        "forecast": ["ics", "lbcs"],
    }
    assert all(step["state"] == "done" for step in content["steps"].values())
    assert content["steps"]["forecast"]["result"]["history"] == ["history.nc"]
    # The log has each step's events, in order
    lines = (cycle / "experiment.log").read_text().splitlines()
    assert lines[0].endswith("INFO experiment of 2024060112 started")
    assert lines[-1].endswith("INFO experiment of 2024060112 done")
    assert any(line.endswith("INFO forecast waiting for ics, lbcs") for line in lines)
    assert any(" INFO forecast started: " in line for line in lines)
    assert lines[-2].endswith("INFO forecast done")


async def test_a_global_experiment_has_no_boundary_conditions(tmp_path):
    agents = Agents(tmp_path, downloaded=True)
    globe = {"resolution": "120km", "name": "globe"}
    await agents.behavior().run_experiment(
        spec_for(
            agents, mesh=globe, ics_ranks=None, forecast_ranks=None, length_hours=24
        )
    )
    names = [name for name, _ in agents.calls]
    assert "make_lbcs" not in names
    mesh, _ = agents.request("generate_mesh")
    # One rank needs no partition
    assert mesh == globe
    (data,) = agents.request("fetch_input_data")
    assert data["ics_or_lbcs"] == "ics"
    assert "forecast_length" not in data and "lbc_interval_hours" not in data
    # A downloaded mesh's static file is given to make_static, which reuses it
    (static,) = agents.request("make_static")
    assert static["mesh"].endswith("globe.static.nc")
    (forecast,) = agents.request("forecast")
    assert "lbcs" not in forecast
    assert forecast["ranks"] == 1 and forecast["length_hours"] == 24


@pytest.mark.parametrize("lbcs_ranks", [1, 2, 8])
async def test_boundary_ranks_of_another_count_need_no_partition(tmp_path, lbcs_ranks):
    """One rank, or the count of the initial conditions or forecast, is partitioned."""
    agents = Agents(tmp_path)
    await agents.behavior().run_experiment(spec_for(agents, lbcs_ranks=lbcs_ranks))
    assert "partition_mesh" not in [name for name, _ in agents.calls]
    (lbcs,) = agents.request("make_lbcs")
    assert lbcs["ranks"] == lbcs_ranks


async def test_boundary_ranks_of_a_third_count_have_a_partition_step(tmp_path):
    agents = Agents(tmp_path, slow=("make_ics",))
    result = await agents.behavior().run_experiment(spec_for(agents, lbcs_ranks=4))
    graph = str(agents.root / "meshes" / "box" / "box.graph.info")
    assert agents.request("partition_mesh") == (graph, 4)
    (lbcs,) = agents.request("make_lbcs")
    assert lbcs["ranks"] == 4
    steps = result["steps"]
    assert steps["partition"]["needs"] == ["mesh"]
    assert steps["partition"]["result"] == f"{graph}.part.4"
    assert steps["lbcs"]["needs"] == ["ics", "ungrib", "partition"]
    # It runs once the mesh is made, while the initial conditions are made
    events = agents.events
    assert events.index("partition_mesh end") < events.index("make_ics end")


async def test_ungrib_and_the_static_fields_do_not_wait_for_the_other_branch(tmp_path):
    """Ungrib needs only the data, and the static fields only the mesh."""
    agents = Agents(tmp_path, slow=("generate_mesh",))
    await agents.behavior().run_experiment(spec_for(agents))
    events = agents.events
    assert events.index("run_ungrib end") < events.index("generate_mesh end")
    agents = Agents(tmp_path / "other", slow=("fetch_input_data",))
    await agents.behavior().run_experiment(spec_for(agents))
    events = agents.events
    assert events.index("make_static end") < events.index("fetch_input_data end")


async def test_a_made_mesh_with_static_fields_gives_make_static_its_grid(tmp_path):
    """A rerun's mesh has both files, and make_static checks its own record."""
    agents = Agents(tmp_path, both=True)
    await agents.behavior().run_experiment(spec_for(agents))
    (static,) = agents.request("make_static")
    assert static["mesh"].endswith("box.grid.nc")


async def test_the_forecast_gets_the_spec_s_intervals_and_step(tmp_path):
    agents = Agents(tmp_path)
    await agents.behavior().run_experiment(
        spec_for(
            agents,
            lbc_interval_hours=3,
            history_interval_hours=1,
            diagnostics_interval_hours=3,
            time_step=150,
        )
    )
    (data,) = agents.request("fetch_input_data")
    assert data["lbc_interval_hours"] == 3
    (forecast,) = agents.request("forecast")
    assert forecast["history_interval_hours"] == 1
    assert forecast["diagnostics_interval_hours"] == 3
    assert forecast["time_step"] == 150


async def test_a_failed_step_skips_what_needs_it(tmp_path):
    agents = Agents(tmp_path, fail={"make_ics": ValueError("no GFS data")})
    with pytest.raises(
        RuntimeError, match="The ics step failed: ValueError: no GFS data"
    ):
        await agents.behavior().run_experiment(spec_for(agents))
    assert "make_lbcs" not in [name for name, _ in agents.calls]
    cycle = agents.root / "2024060112"
    content = json.loads((cycle / "experiment.json").read_text())
    assert content["state"] == "failed"
    states = {name: step["state"] for name, step in content["steps"].items()}
    assert states == {
        "mesh": "done",
        "input_data": "done",
        "static": "done",
        "ungrib": "done",
        "ics": "failed",
        "lbcs": "skipped",
        "forecast": "skipped",
    }
    log = (cycle / "experiment.log").read_text()
    assert "ERROR ics failed: ValueError: no GFS data" in log
    assert "WARNING forecast skipped, since ics did not finish" in log
    assert log.splitlines()[-1].endswith("ERROR experiment of 2024060112 failed")


async def test_a_failed_branch_lets_the_other_run_to_its_end(tmp_path):
    agents = Agents(tmp_path, fail={"generate_mesh": OSError("no space")})
    with pytest.raises(RuntimeError, match="The mesh step failed: OSError"):
        await agents.behavior().run_experiment(spec_for(agents))
    content = json.loads((agents.root / "2024060112" / "experiment.json").read_text())
    assert content["steps"]["input_data"]["state"] == "done"
    assert content["steps"]["ungrib"]["state"] == "done"
    assert content["steps"]["static"]["state"] == "skipped"


async def test_a_cancelled_experiment_is_recorded(tmp_path):
    agents = Agents(tmp_path, slow=("generate_mesh",))
    run = asyncio.create_task(agents.behavior().run_experiment(spec_for(agents)))
    while "generate_mesh start" not in agents.events:
        await asyncio.sleep(0.01)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    cycle = agents.root / "2024060112"
    content = json.loads((cycle / "experiment.json").read_text())
    assert content["state"] == "cancelled"
    assert content["steps"]["mesh"]["state"] == "cancelled"
    lines = (cycle / "experiment.log").read_text().splitlines()
    # The steps' cancellations are in the log, before the experiment's
    assert any(
        line.endswith(
            "WARNING mesh cancelled; its action, if it started, runs to its end"
        )
        for line in lines
    )
    assert lines[-1].endswith("ERROR experiment of 2024060112 cancelled")


async def test_runs_of_one_cycle_wait_for_each_other(tmp_path):
    agents = Agents(tmp_path)
    behavior = agents.behavior()
    first, second = await asyncio.gather(
        behavior.run_experiment(spec_for(agents)),
        behavior.run_experiment(spec_for(agents)),
    )
    assert first["state"] == second["state"] == "done"
    # The second run's steps started after the first run's forecast ended
    end = agents.events.index("forecast end")
    assert "generate_mesh start" in agents.events[end:]
    assert agents.events[:end].count("generate_mesh start") == 1
    lines = (agents.root / "2024060112" / "experiment.log").read_text().splitlines()
    messages = [line.split(" ", 1)[1] for line in lines]
    assert messages.count("INFO experiment of 2024060112 started") == 2
    # Each run's lines are written once, and no run's logger is left behind
    assert messages.count("INFO forecast done") == 2
    assert not [
        name
        for name in logging.Logger.manager.loggerDict
        if name.startswith("chiltepin.agents.mpas.experiment.run-")
    ]


async def test_a_regional_block_of_none_is_a_global_mesh(tmp_path):
    agents = Agents(tmp_path, downloaded=True)
    await agents.behavior().run_experiment(
        spec_for(
            agents, mesh={"resolution": "120km", "name": "globe", "regional": None}
        )
    )
    assert "make_lbcs" not in [name for name, _ in agents.calls]


def test_the_behavior_is_picklable_with_its_locks():
    import pickle

    behavior = _ExperimentBehavior("mesh", "data", "wps", "model")
    behavior._locks["x"] = asyncio.Lock()
    restored = pickle.loads(pickle.dumps(behavior))
    assert restored.mesh_agent == "mesh" and restored.model_agent == "model"
    assert restored._locks == {}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"experiment": None}, "experiment must be a non-empty path"),
        ({"cycle": 2024060112}, "cycle must be a real time written as YYYYMMDDHH"),
        ({"cycle": "2024-06-01"}, "cycle must be a real time"),
        ({"cycle": "2024023112"}, "cycle must be a real time"),
        ({"cycle": "20240601１２"}, "cycle must be a real time"),
        ({"cycle": None}, "cycle must be a real time"),
        ({"geog_dir": ""}, "geog_dir must be a non-empty path"),
        ({"mesh": []}, "mesh must be a dict, got list"),
        ({"mesh": {"resolution": "50km"}}, "mesh must have a name"),
        (
            {"mesh": {**REGION, "forecast_ranks": 2}},
            "sets forecast_ranks of mesh",
        ),
        ({"mesh": {**REGION, "init_ranks": 2}}, "sets init_ranks of mesh"),
        (
            {"mesh": {"name": "box", "prompt": "15 km over Texas"}},
            "cannot be a prompt, .* whether it is regional. .* generate_mesh .* "
            "mesh_config_from_prompt makes from a prompt, as its mesh_config",
        ),
        ({"input_data": "GFS"}, "input_data must be a dict"),
        (
            {"input_data": {"yyyymmddhh": "2024060100", "output_path": "/x"}},
            "sets output_path, yyyymmddhh of input_data",
        ),
        ({"length_hours": None}, "length_hours must be a positive whole number"),
        ({"length_hours": 0}, "length_hours must be"),
        ({"lbc_interval_hours": 2.5}, "lbc_interval_hours must be"),
        ({"length_hours": 8}, r"length_hours \(8\) must be a whole number of"),
        ({"ics_ranks": 0}, "ics_ranks must be a positive integer"),
        ({"lbcs_ranks": True}, "lbcs_ranks must be a positive integer"),
        ({"forecast_ranks": "8"}, "forecast_ranks must be a positive integer"),
        ({"ranks": 4}, "Unknown spec keys: ranks"),
        ({"extra": 1}, "Unknown spec keys: extra"),
    ],
)
async def test_an_invalid_spec_is_refused_before_any_step(tmp_path, change, message):
    agents = Agents(tmp_path)
    with pytest.raises(ValueError, match=message):
        await agents.behavior().run_experiment(spec_for(agents, **change))
    assert agents.calls == []
    assert not agents.root.exists()


async def test_a_spec_must_be_a_dict(tmp_path):
    with pytest.raises(ValueError, match="The spec must be a dict, got list"):
        await Agents(tmp_path).behavior().run_experiment([])
