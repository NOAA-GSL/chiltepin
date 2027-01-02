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

    def __init__(
        self,
        tmp_path,
        downloaded=False,
        fail=None,
        both=False,
        slow=(),
        upp=False,
        plots=False,
        cells=2562,
        meshed=None,
        data=None,
    ):
        self.calls = []
        self.options = {}
        self.cells = cells
        self.meshed = meshed
        self.data = data
        self.events = []
        self.root = tmp_path / "experiment"
        self.fail = fail or {}
        self.downloaded = downloaded
        self.both = both
        self.slow = slow
        self.mesh_agent = self._agent(
            {
                "generate_mesh": self.generate_mesh,
                "mesh_config_from_prompt": self.mesh_config_from_prompt,
            }
        )
        self.input_data_agent = self._agent(
            {
                "fetch_input_data": self.fetch_input_data,
                "input_data_request_from_prompt": self.input_data_request_from_prompt,
            }
        )
        self.wps_agent = self._agent({"run_ungrib": self.run_ungrib})
        self.model_agent = self._agent(
            {
                "make_static": self.make_static,
                "make_ics": self.make_ics,
                "make_lbcs": self.make_lbcs,
                "forecast": self.forecast,
            }
        )
        self.mpassit_agent = self._agent({"run_mpassit": self.run_mpassit})
        self.upp_agent = self._agent({"run_upp": self.run_upp}) if upp else None
        self.plot_agent = self._agent({"plot_upp": self.plot_upp}) if plots else None

    def _agent(self, actions):
        agent = type("Handle", (), {})()
        for name, action in actions.items():
            setattr(agent, name, AsyncMock(side_effect=self._recorded(name, action)))
        return agent

    def _recorded(self, name, action):
        async def call(*args, **options):
            self.calls.append((name, args))
            self.options[name] = options
            self.events.append(f"{name} start")
            await asyncio.sleep(0.2 if name in self.slow else 0.01)
            if name in self.fail:
                raise self.fail[name]
            self.events.append(f"{name} end")
            return action(*args, **options)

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
        graph = {"graph": str(directory / f"{request['name']}.graph.info")}
        cells = {} if self.cells is None else {"cells": self.cells}
        return {**made, **graph, **cells}

    def mesh_config_from_prompt(self, prompt, model, reasoning_effort=None):
        return self.meshed or {"mesh_config": dict(REGION)}

    def input_data_request_from_prompt(self, prompt, model, reasoning_effort=None):
        return self.data or {
            "request": {
                "yyyymmddhh": "2024091212",
                "source": "gfs",
                "grid": "0p25",
                "ics_or_lbcs": "both",
                "forecast_length": 48,
                "lbc_interval_hours": 3,
            },
            "defaults": {"source": "GFS, since the prompt does not say"},
        }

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

    def run_mpassit(self, request):
        return {"run_dir": request["run_dir"], "outputs": []}

    def run_upp(self, request):
        return {"run_dir": request["run_dir"], "outputs": []}

    def plot_upp(self, request):
        return {"run_dir": request["run_dir"], "outputs": []}

    def behavior(self):
        return _ExperimentBehavior(
            self.mesh_agent,
            self.input_data_agent,
            self.wps_agent,
            self.model_agent,
            self.mpassit_agent,
            self.upp_agent,
            self.plot_agent,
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
    assert order[-4:] == ["make_ics", "make_lbcs", "forecast", "run_mpassit"]
    mesh, mesh_data_dir = agents.request("generate_mesh")
    # Partitioned for the initial and boundary conditions, which share a
    # count, for the forecast, and for MPASSIT, on one rank
    assert mesh == {**REGION, "ranks": [1, 2, 8]}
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
    (mpassit,) = agents.request("run_mpassit")
    assert mpassit == {
        "forecast": str(cycle / "forecast"),
        "mpassit_dir": str(root / "tools" / "mpassit"),
        "run_dir": str(cycle / "mpassit"),
        "ranks": 1,
    }
    # The manifest records the spec and every step, with what it needs
    manifest = cycle / "experiment.json"
    assert result["manifest"] == str(manifest)
    assert result["log"] == str(cycle / "experiment.log")
    content = json.loads(manifest.read_text())
    # The result is the manifest without the spec and the steps' arguments and
    # results, which can be too large for the exchange
    assert set(result) == {"state", "started", "finished", "steps", "manifest", "log"}
    for key in ("state", "started", "finished"):
        assert result[key] == content[key]
    assert result["steps"] == {
        name: {
            key: value
            for key, value in step.items()
            if key not in ("arguments", "result")
        }
        for name, step in content["steps"].items()
    }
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
        "mpassit": ["forecast"],
    }
    assert all(step["state"] == "done" for step in content["steps"].values())
    assert content["steps"]["forecast"]["result"]["history"] == ["history.nc"]
    # The log has each step's events, in order
    lines = (cycle / "experiment.log").read_text().splitlines()
    assert lines[0].endswith("INFO experiment of 2024060112 started")
    assert lines[-1].endswith("INFO experiment of 2024060112 done")
    assert any(line.endswith("INFO forecast waiting for ics, lbcs") for line in lines)
    assert any(" INFO forecast started: " in line for line in lines)
    assert lines[-2].endswith("INFO mpassit done")


async def test_the_result_says_which_steps_were_reused(tmp_path, monkeypatch):
    def forecast(self, request):
        return {"run_dir": request["run_dir"], "history": [], "reused": True}

    monkeypatch.setattr(Agents, "forecast", forecast)
    agents = Agents(tmp_path)
    result = await agents.behavior().run_experiment(spec_for(agents))
    assert result["steps"]["forecast"]["reused"] is True
    assert "reused" not in result["steps"]["mpassit"]


async def test_a_count_of_reused_files_is_not_whether_a_step_was_reused(
    tmp_path, monkeypatch
):
    def fetch_input_data(self, request):
        return {"complete": True, "reused": 3}

    monkeypatch.setattr(Agents, "fetch_input_data", fetch_input_data)
    agents = Agents(tmp_path)
    result = await agents.behavior().run_experiment(spec_for(agents))
    assert "reused" not in result["steps"]["input_data"]


async def test_a_failed_step_s_error_is_in_the_result_s_manifest(tmp_path):
    agents = Agents(tmp_path, fail={"forecast": RuntimeError("unstable")})
    with pytest.raises(RuntimeError, match="The forecast step failed"):
        await agents.behavior().run_experiment(spec_for(agents))
    manifest = json.loads((agents.root / "2024060112" / "experiment.json").read_text())
    assert manifest["steps"]["forecast"]["error"] == "RuntimeError: unstable"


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
    # One rank, which the mesh agent does not partition for
    assert mesh == {**globe, "ranks": [1]}
    (data,) = agents.request("fetch_input_data")
    assert data["ics_or_lbcs"] == "ics"
    assert "forecast_length" not in data and "lbc_interval_hours" not in data
    # A downloaded mesh's static file is given to make_static, which reuses it
    (static,) = agents.request("make_static")
    assert static["mesh"].endswith("globe.static.nc")
    (forecast,) = agents.request("forecast")
    assert "lbcs" not in forecast
    assert forecast["ranks"] == 1 and forecast["length_hours"] == 24


@pytest.mark.parametrize(
    ("changes", "ranks"),
    [
        # MPASSIT's one rank, by default, needs no partition
        ({"lbcs_ranks": 1}, [1, 2, 8]),
        ({"lbcs_ranks": 8, "mpassit_ranks": 8}, [2, 8]),
        ({"lbcs_ranks": 4}, [1, 2, 4, 8]),
        ({"mpassit_ranks": 6}, [2, 6, 8]),
        ({"lbcs_ranks": 4, "mesh": {**REGION, "ranks": [16, 8]}}, [1, 2, 4, 8, 16]),
        ({"mesh": {**REGION, "ranks": {3}}}, [1, 2, 3, 8]),
        ({"mesh": {**REGION, "ranks": ()}}, [1, 2, 8]),
    ],
)
async def test_the_mesh_is_partitioned_for_every_step_and_its_own_ranks(
    tmp_path, changes, ranks
):
    agents = Agents(tmp_path)
    await agents.behavior().run_experiment(spec_for(agents, **changes))
    mesh, _ = agents.request("generate_mesh")
    assert mesh["ranks"] == ranks
    (lbcs,) = agents.request("make_lbcs")
    assert lbcs["ranks"] == changes.get("lbcs_ranks", 2)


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


async def test_the_forecast_gets_the_spec_s_intervals_step_and_suite(tmp_path):
    agents = Agents(tmp_path)
    await agents.behavior().run_experiment(
        spec_for(
            agents,
            lbc_interval_hours=3,
            history_interval_hours=1,
            diagnostics_interval_hours=3,
            time_step=150,
            physics_suite="convection_permitting",
        )
    )
    (data,) = agents.request("fetch_input_data")
    assert data["lbc_interval_hours"] == 3
    (forecast,) = agents.request("forecast")
    assert forecast["history_interval_hours"] == 1
    assert forecast["diagnostics_interval_hours"] == 3
    assert forecast["time_step"] == 150
    assert forecast["physics_suite"] == "convection_permitting"


async def test_a_failed_step_skips_what_needs_it(tmp_path):
    agents = Agents(tmp_path, fail={"make_ics": ValueError("no GFS data")})
    with pytest.raises(
        RuntimeError, match="The ics step failed: ValueError: no GFS data"
    ) as failure:
        await agents.behavior().run_experiment(spec_for(agents))
    assert "make_lbcs" not in [name for name, _ in agents.calls]
    cycle = agents.root / "2024060112"
    # It says where the run's records are, and keeps the agent's error
    assert str(failure.value).endswith(
        f"no GFS data\nSee the log, {cycle / 'experiment.log'}, and the "
        f"manifest, {cycle / 'experiment.json'}."
    )
    assert isinstance(failure.value.__cause__, ValueError)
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
        "mpassit": "skipped",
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
    # The second run's steps started after the first run's last step ended
    end = agents.events.index("run_mpassit end")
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

    behavior = _ExperimentBehavior("mesh", "data", "wps", "model", "mpassit")
    behavior._locks["x"] = asyncio.Lock()
    restored = pickle.loads(pickle.dumps(behavior))
    assert restored.mesh_agent == "mesh" and restored.mpassit_agent == "mpassit"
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
            {"mesh": {**REGION, "ranks": 4}},
            "ranks of mesh must be a list or set of positive integers, got 4",
        ),
        ({"mesh": {**REGION, "ranks": [4, "8"]}}, "ranks of mesh must be a list"),
        ({"mesh": {**REGION, "ranks": [0]}}, "ranks of mesh must be a list"),
        ({"mesh": {**REGION, "ranks": [True]}}, "ranks of mesh must be a list"),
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
        ({"mpassit_ranks": 0}, "mpassit_ranks must be a positive integer"),
        ({"physics_suite": "hrrrv5"}, "physics_suite must be one of"),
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


# UPP


async def test_with_a_upp_agent_upp_writes_from_mpassit_s_files(tmp_path):
    agents = Agents(tmp_path, upp=True)
    result = await agents.behavior().run_experiment(spec_for(agents, upp_ranks=3))
    cycle = agents.root / "2024060112"
    (upp,) = agents.request("run_upp")
    assert upp == {
        "mpassit": str(cycle / "mpassit"),
        "upp_dir": str(agents.root / "tools" / "upp"),
        "run_dir": str(cycle / "upp"),
        "ranks": 3,
    }
    assert result["steps"]["upp"]["needs"] == ["mpassit"]
    assert result["steps"]["upp"]["state"] == "done"
    # It runs last, and needs no partition of the mesh
    assert agents.events[-2:] == ["run_upp start", "run_upp end"]
    (mesh, _) = agents.request("generate_mesh")
    assert 3 not in mesh["ranks"]


async def test_upp_runs_on_one_rank_by_default(tmp_path):
    agents = Agents(tmp_path, upp=True)
    await agents.behavior().run_experiment(spec_for(agents))
    (upp,) = agents.request("run_upp")
    assert upp["ranks"] == 1


async def test_without_a_upp_agent_the_experiment_ends_with_mpassit(tmp_path):
    agents = Agents(tmp_path)
    result = await agents.behavior().run_experiment(spec_for(agents))
    assert "upp" not in result["steps"]
    with pytest.raises(ValueError, match="upp_ranks is for an experiment agent"):
        await agents.behavior().run_experiment(spec_for(agents, upp_ranks=2))


async def test_with_a_plot_agent_maps_are_drawn_of_upp_s_files(tmp_path):
    agents = Agents(tmp_path, upp=True, plots=True)
    result = await agents.behavior().run_experiment(spec_for(agents))
    cycle = agents.root / "2024060112"
    (plots,) = agents.request("plot_upp")
    assert plots == {
        "upp": str(cycle / "upp"),
        "plot_dir": str(agents.root / "tools" / "plots"),
        "run_dir": str(cycle / "plots"),
    }
    assert result["steps"]["plots"]["needs"] == ["upp"]
    assert result["steps"]["plots"]["state"] == "done"
    assert agents.events[-4:] == [
        "run_upp start",
        "run_upp end",
        "plot_upp start",
        "plot_upp end",
    ]


async def test_maps_are_skipped_if_upp_fails(tmp_path):
    agents = Agents(tmp_path, upp=True, plots=True, fail={"run_upp": RuntimeError("x")})
    with pytest.raises(RuntimeError, match="The upp step failed"):
        await agents.behavior().run_experiment(spec_for(agents))
    assert "plot_upp" not in [name for name, _ in agents.calls]


def test_a_plot_agent_needs_a_upp_agent(tmp_path):
    agents = Agents(tmp_path, plots=True)
    with pytest.raises(ValueError, match="A plot_agent draws maps of UPP's files"):
        agents.behavior()


async def test_upp_ranks_are_a_positive_integer(tmp_path):
    agents = Agents(tmp_path, upp=True)
    with pytest.raises(ValueError, match="upp_ranks must be a positive integer"):
        await agents.behavior().run_experiment(spec_for(agents, upp_ranks=0))


PROMPT = (
    "A 48 hour forecast on a 12 km mesh over central Europe from 12 UTC on "
    "September 12, 2024, with hourly output"
)
MODEL = "bedrock/us.anthropic.claude-sonnet-5-5"


def template_for(tmp_path, **changes):
    template = {
        "experiments_dir": str(tmp_path / "experiments"),
        "geog_dir": "/data/geog",
        "input_data": {"stores": ["aws"], "grid": "1p00"},
        **changes,
    }
    return {key: value for key, value in template.items() if value is not None}


async def test_a_prompt_gives_a_spec_with_its_mesh_made(tmp_path):
    agents = Agents(tmp_path, upp=True)
    template = template_for(
        tmp_path, time_step=60, mpassit_ranks=16, upp_ranks=16, cores_per_node=96
    )
    result = await agents.behavior().spec_from_prompt(PROMPT, MODEL, template)
    experiment = tmp_path / "experiments" / "box"
    mesh = {**REGION, "plot": True}
    assert agents.request("mesh_config_from_prompt") == (PROMPT, MODEL)
    assert agents.request("input_data_request_from_prompt") == (PROMPT, MODEL)
    assert agents.options["mesh_config_from_prompt"] == {"reasoning_effort": None}
    assert agents.request("generate_mesh") == (mesh, str(experiment / "meshes"))
    assert result["spec"] == {
        "experiment": str(experiment),
        "cycle": "2024091212",
        "mesh": mesh,
        "input_data": {"stores": ["aws"], "grid": "0p25", "source": "gfs"},
        "geog_dir": "/data/geog",
        "length_hours": 48,
        "lbc_interval_hours": 3,
        "history_interval_hours": 1,
        "diagnostics_interval_hours": 1,
        "time_step": 60,
        "mpassit_ranks": 16,
        "upp_ranks": 16,
        # A whole node of 96 cores, at most a rank for each 100 of 2562 cells
        "forecast_ranks": 25,
        "ics_ranks": 25,
        "lbcs_ranks": 25,
    }
    assert result["cells"] == 2562
    assert result["mesh"]["cells"] == 2562
    assert result["input_data_defaults"] == {
        "source": "GFS, since the prompt does not say"
    }
    assert result["defaults"]["time_step"] == "the template's"
    assert "whole nodes of 96 cores" in result["defaults"]["forecast_ranks"]
    assert not {"corrected", "fallback", "merged"} & set(result)


async def test_the_prompt_is_read_for_mesh_and_times_at_once(tmp_path):
    agents = Agents(
        tmp_path, slow=("mesh_config_from_prompt", "input_data_request_from_prompt")
    )
    await agents.behavior().spec_from_prompt(PROMPT, MODEL, template_for(tmp_path))
    assert agents.events[:2] == [
        "mesh_config_from_prompt start",
        "input_data_request_from_prompt start",
    ]
    assert agents.events.index("generate_mesh start") > agents.events.index(
        "input_data_request_from_prompt end"
    )


async def test_the_reasoning_effort_goes_to_both_readers(tmp_path):
    agents = Agents(tmp_path)
    await agents.behavior().spec_from_prompt(
        PROMPT, MODEL, template_for(tmp_path), reasoning_effort="low"
    )
    for name in ("mesh_config_from_prompt", "input_data_request_from_prompt"):
        assert agents.options[name] == {"reasoning_effort": "low"}


async def test_the_ranks_are_for_the_made_mesh_s_cells(tmp_path):
    agents = Agents(tmp_path, cells=100_000)
    template = template_for(tmp_path, cores_per_node=96, cells_per_rank=500)
    result = await agents.behavior().spec_from_prompt(PROMPT, MODEL, template)
    spec = result["spec"]
    assert (spec["forecast_ranks"], spec["ics_ranks"], spec["lbcs_ranks"]) == (
        288,
        96,
        96,
    )


async def test_upp_ranks_are_left_out_without_a_upp_agent(tmp_path):
    agents = Agents(tmp_path)
    template = template_for(tmp_path, upp_ranks=16)
    result = await agents.behavior().spec_from_prompt(PROMPT, MODEL, template)
    assert "upp_ranks" not in result["spec"]


async def test_what_the_readers_corrected_or_merged_is_returned(tmp_path):
    data = {
        "request": {"yyyymmddhh": "2024092612", "forecast_length": 24},
        "defaults": {},
        "corrected": "the cycle was not a date",
    }
    meshed = {
        "mesh_config": dict(REGION),
        "fallback": "the smaller mesh",
        "merged": ["two boxes"],
    }
    agents = Agents(tmp_path, meshed=meshed, data=data)
    result = await agents.behavior().spec_from_prompt(
        PROMPT, MODEL, template_for(tmp_path)
    )
    assert result["corrected"] == "the cycle was not a date"
    assert result["fallback"] == "the smaller mesh"
    assert result["merged"] == ["two boxes"]
    assert result["input_data_defaults"] == {}


async def test_a_mesh_without_a_cell_count_is_refused(tmp_path):
    agents = Agents(tmp_path, cells=None)
    with pytest.raises(RuntimeError, match="its cells are not known"):
        await agents.behavior().spec_from_prompt(PROMPT, MODEL, template_for(tmp_path))


@pytest.mark.parametrize("name", [None, "", "  ", 3])
async def test_a_mesh_from_the_prompt_needs_a_name(tmp_path, name):
    config = {key: value for key, value in REGION.items() if key != "name"}
    if name is not None:
        config["name"] = name
    agents = Agents(tmp_path, meshed={"mesh_config": config})
    with pytest.raises(ValueError, match="has no name"):
        await agents.behavior().spec_from_prompt(PROMPT, MODEL, template_for(tmp_path))
    assert "generate_mesh" not in [called for called, _ in agents.calls]


@pytest.mark.parametrize(
    "prompt, model, message",
    [
        ("", MODEL, "prompt must be a non-empty string"),
        (None, MODEL, "prompt must be a non-empty string"),
        (PROMPT, "  ", "model must be a non-empty string"),
        (PROMPT, 3, "model must be a non-empty string"),
    ],
)
async def test_an_invalid_prompt_or_model_is_refused(tmp_path, prompt, model, message):
    agents = Agents(tmp_path)
    with pytest.raises(ValueError, match=message):
        await agents.behavior().spec_from_prompt(prompt, model, template_for(tmp_path))
    assert agents.calls == []


async def test_an_invalid_template_is_refused_before_the_prompt_is_read(tmp_path):
    agents = Agents(tmp_path)
    with pytest.raises(ValueError, match="The template needs geog_dir"):
        await agents.behavior().spec_from_prompt(
            PROMPT, MODEL, template_for(tmp_path, geog_dir="")
        )
    assert agents.calls == []


@pytest.mark.parametrize(
    "request_, template, message",
    [
        (
            {"first_cycle": "2024091200", "last_cycle": "2024091300"},
            {},
            "runs of several cycles",
        ),
        (
            {"yyyymmddhh": "2024091212", "forecast_length": 48},
            {"lbc_interval_hours": 5},
            r"length_hours \(48\) must be a whole number of\s+lbc_interval_hours",
        ),
        (
            {"yyyymmddhh": "2024091212", "forecast_length": 48},
            {"physics_suite": "nonsense"},
            "nonsense",
        ),
    ],
)
async def test_a_spec_that_would_be_invalid_is_refused_before_the_mesh(
    tmp_path, request_, template, message
):
    agents = Agents(tmp_path, data={"request": request_})
    with pytest.raises(ValueError, match=message):
        await agents.behavior().spec_from_prompt(
            PROMPT, MODEL, template_for(tmp_path, **template)
        )
    assert "generate_mesh" not in [called for called, _ in agents.calls]


async def test_a_reader_s_failure_is_raised(tmp_path):
    agents = Agents(
        tmp_path, fail={"input_data_request_from_prompt": RuntimeError("no model")}
    )
    with pytest.raises(RuntimeError, match="no model"):
        await agents.behavior().spec_from_prompt(PROMPT, MODEL, template_for(tmp_path))
    assert "generate_mesh" not in [called for called, _ in agents.calls]
