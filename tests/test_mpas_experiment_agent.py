# SPDX-License-Identifier: Apache-2.0
"""Tests of the MPAS experiment agent, with the agents of its steps stood in."""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from chiltepin.agents.mpas import ExperimentAgent
from chiltepin.agents.mpas.experiment import _ExperimentBehavior


class Agents:
    """Stand-ins for the handles of the step agents, which record their calls."""

    def __init__(self, tmp_path, downloaded=False, fail=None, both=False):
        self.calls = []
        self.root = tmp_path / "experiment"
        self.fail = fail or {}
        self.downloaded = downloaded
        self.both = both
        self.mesh_agent = self._agent({"generate_mesh": self.generate_mesh})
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
            await asyncio.sleep(0.01)
            if name in self.fail:
                raise self.fail[name]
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
        return {kind: str(directory / f"{request['name']}.{kind}.nc") for kind in kinds}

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
        "ranks": 4,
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
    # The mesh and data, then the static fields and ungrib, at the same time
    assert set(order[:2]) == {"generate_mesh", "fetch_input_data"}
    assert set(order[2:4]) == {"make_static", "run_ungrib"}
    assert order[4:] == ["make_ics", "make_lbcs", "forecast"]
    mesh, mesh_data_dir = agents.request("generate_mesh")
    assert mesh == {**REGION, "forecast_ranks": 4}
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
        "ranks": 4,
    }
    (lbcs,) = agents.request("make_lbcs")
    assert lbcs == {
        "ics": str(cycle / "make_ics"),
        "ungrib": str(cycle / "ungrib" / "ungrib.json"),
        "mpas_dir": str(root / "tools" / "mpas"),
        "run_dir": str(cycle / "make_lbcs"),
        "ranks": 4,
    }
    (forecast,) = agents.request("forecast")
    assert forecast == {
        "ics": str(cycle / "make_ics"),
        "lbcs": str(cycle / "make_lbcs"),
        "mpas_dir": str(root / "tools" / "mpas"),
        "run_dir": str(cycle / "forecast"),
        "length_hours": 12,
        "ranks": 4,
    }
    # The manifest records the spec and every step
    manifest = cycle / "experiment.json"
    assert result["manifest"] == str(manifest)
    content = json.loads(manifest.read_text())
    assert {**content, "manifest": str(manifest)} == result
    assert content["state"] == "done"
    assert content["spec"] == spec_for(agents)
    assert list(content["steps"]) == [
        "mesh",
        "input_data",
        "static",
        "ungrib",
        "ics",
        "lbcs",
        "forecast",
    ]
    assert content["steps"]["forecast"]["result"]["history"] == ["history.nc"]


async def test_a_global_experiment_has_no_boundary_conditions(tmp_path):
    agents = Agents(tmp_path, downloaded=True)
    globe = {"resolution": "120km", "name": "globe"}
    await agents.behavior().run_experiment(
        spec_for(agents, mesh=globe, ranks=None, length_hours=24)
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


async def test_a_failed_step_stops_the_experiment(tmp_path):
    agents = Agents(tmp_path, fail={"make_ics": ValueError("no GFS data")})
    with pytest.raises(
        RuntimeError, match="The ics step failed: ValueError: no GFS data"
    ):
        await agents.behavior().run_experiment(spec_for(agents))
    assert "make_lbcs" not in [name for name, _ in agents.calls]
    content = json.loads((agents.root / "2024060112" / "experiment.json").read_text())
    assert content["state"] == "failed"
    assert content["steps"]["ics"]["state"] == "failed"
    assert content["steps"]["static"]["state"] == "done"


async def test_a_failure_of_two_steps_at_once_waits_for_both(tmp_path):
    agents = Agents(tmp_path, fail={"generate_mesh": OSError("no space")})
    with pytest.raises(RuntimeError, match="The mesh step failed: OSError"):
        await agents.behavior().run_experiment(spec_for(agents))
    content = json.loads((agents.root / "2024060112" / "experiment.json").read_text())
    assert content["steps"]["input_data"]["state"] == "done"
    assert "static" not in content["steps"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"experiment": None}, "experiment must be a non-empty path"),
        ({"cycle": 2024060112}, "cycle must be YYYYMMDDHH"),
        ({"cycle": "2024-06-01"}, "A cycle is a time or YYYYMMDDHH"),
        ({"geog_dir": ""}, "geog_dir must be a non-empty path"),
        ({"mesh": []}, "mesh must be a dict, got list"),
        ({"mesh": {"resolution": "50km"}}, "mesh must have a name"),
        (
            {"mesh": {**REGION, "forecast_ranks": 2}},
            "sets forecast_ranks of mesh",
        ),
        ({"mesh": {"name": "box", "prompt": "15 km over Texas"}}, "cannot be a prompt"),
        ({"input_data": "GFS"}, "input_data must be a dict"),
        (
            {"input_data": {"yyyymmddhh": "2024060100", "output_path": "/x"}},
            "sets output_path, yyyymmddhh of input_data",
        ),
        ({"length_hours": None}, "length_hours must be a positive whole number"),
        ({"length_hours": 0}, "length_hours must be"),
        ({"lbc_interval_hours": 2.5}, "lbc_interval_hours must be"),
        ({"length_hours": 8}, r"length_hours \(8\) must be a whole number of"),
        ({"ranks": 0}, "ranks must be a positive integer"),
        ({"ranks": True}, "ranks must be a positive integer"),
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
