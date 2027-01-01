# SPDX-License-Identifier: Apache-2.0
"""Run a real MPAS case from end to end: mesh, data, WPS, model, MPASSIT, UPP, maps.

Launches the built-in agents with a platform's resources, and an experiment
agent with their handles, runs the case's experiment, and prints where its maps
are. Running a case again reuses every step it has done, so a run that fails
or is stopped can be run again to go on from where it ended.

Usage::

    python run_case.py PLATFORM CASE [--root ROOT]

PLATFORM is a platform configuration, such as ``platforms/aws-pcluster.yaml``,
with ``service``, ``compute`` and ``mpi`` resources and a ``upp_environment``.
Its ``agent_resources`` can give an agent another of its resources under a
resource's name, such as ``{"upp": {"mpi": "mpi-small"}}`` for UPP's MPI runs
on smaller nodes.
CASE is a case file, such as ``cases/conus-12km.yaml``: the experiment's spec,
as the experiment agent's ``run_experiment`` takes it, and the agents' launch
settings. Relative paths in the case are taken from the case file's directory.

The agents run on the platform's ``agents`` resource, if it has one, such as a
Globus Compute endpoint with a localhost provider on a machine that sees the
experiment's files and reaches the Academy Exchange, or else here. Run from
another machine, ROOT is where this directory is on the platform, such as
/scratch1/chiltepin/real-cases, and the case's relative paths are taken from
there.

Needs ``chiltepin login`` first, and chiltepin with the ``mpas`` and ``plots``
extras in the Python that runs this, and the Python the platform's resources
run, of the same Python version if they are reached through an endpoint.
"""

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import yaml

# This script's directory, which the cases are in
HERE = Path(__file__).resolve().parent
# The agents' keys of a case's agents settings, and the launch arguments each
# takes from them
AGENT_SETTINGS = {
    "mesh": ("work_dir",),
    "model": ("build_jobs", "ranks_per_node"),
    "mpassit": ("build_jobs", "ranks_per_node"),
    "upp": ("build_jobs", "ranks_per_node"),
}
# The spec's keys that are paths, made absolute from the case's directory
PATH_KEYS = ("experiment", "geog_dir")
# The agents a case runs at once: one for each step's tools, and the experiment's
AGENTS = 8


def case_dir(path: Path, root: str | None) -> str:
    """Return the directory a case's relative paths are taken from.

    Parameters
    ----------
    path : Path
        The case file
    root : str or None
        Where this script's directory is on the platform, or None if here

    Returns
    -------
    str
        The case file's directory, here, or where it is under ``root``
    """
    here = path.resolve().parent
    if root is None:
        return str(here)
    return os.path.normpath(os.path.join(root, os.path.relpath(here, HERE)))


def absolute(base: str, value: str) -> str:
    """Return a case's path made absolute from ``base``, with ``~`` expanded."""
    return os.path.normpath(os.path.join(base, os.path.expanduser(value)))


def read_case(
    path: Path, root: str | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a case's experiment spec and its agents' settings.

    Parameters
    ----------
    path : Path
        The case file
    root : str, optional
        Where this script's directory is on the platform, if not here

    Returns
    -------
    tuple
        The spec, with its paths made absolute, and the agents' settings, by
        agent, with the mesh agent's ``work_dir`` made absolute

    Raises
    ------
    ValueError
        If the file has keys other than ``spec`` and ``agents``, or an agent's
        setting the agent does not take.
    """
    content = yaml.safe_load(path.read_text())
    if not isinstance(content, dict) or not set(content) <= {"spec", "agents"}:
        raise ValueError(f"{path} must have a spec and, optionally, agents")
    base = case_dir(path, root)
    spec = dict(content["spec"])
    for key in PATH_KEYS:
        if key in spec:
            spec[key] = absolute(base, spec[key])
    agents = {
        name: dict(settings) for name, settings in content.get("agents", {}).items()
    }
    for name, settings in agents.items():
        allowed = AGENT_SETTINGS.get(name)
        if allowed is None or not set(settings) <= set(allowed):
            raise ValueError(
                f"{path}: agents.{name} must be one of {sorted(AGENT_SETTINGS)}, "
                f"with only the settings it takes, got {settings!r}"
            )
    mesh = agents.setdefault("mesh", {})
    mesh["work_dir"] = absolute(
        base, mesh.get("work_dir", os.path.join(spec["experiment"], "mesh-work"))
    )
    return spec, agents


def summarize(result: dict[str, Any]) -> None:
    """Print each step's state and time, and where the maps are."""
    for name, step in result["steps"].items():
        print(
            f"{name:12s} {step['state']:9s} {step.get('started', '')} "
            f"{step.get('finished', '')}"
        )
    plots = result["steps"].get("plots", {}).get("result")
    if plots:
        images = sum(len(output["images"]) for output in plots["outputs"])
        print(f"\n{images} maps of {len(plots['outputs'])} times in {plots['run_dir']}")
        skipped = {
            name: why
            for output in plots["outputs"]
            for name, why in output["skipped"].items()
        }
        for name, why in sorted(skipped.items()):
            print(f"  skipped {name}: {why}")
    print(f"\nManifest: {result['manifest']}\nLog: {result['log']}")


async def run(platform_file: Path, case_file: Path, root: str | None = None) -> int:
    """Launch the agents and run the case's experiment.

    Parameters
    ----------
    platform_file : Path
        The platform configuration
    case_file : Path
        The case
    root : str, optional
        Where this script's directory is on the platform, if the agents run
        there and not here

    Returns
    -------
    int
        0 if the experiment is done, 1 if a step failed
    """
    import chiltepin.configure
    from chiltepin import AgentRuntime, Workflow
    from chiltepin.agents.data import InputDataAgent
    from chiltepin.agents.mpas import (
        ExperimentAgent,
        MeshAgent,
        ModelAgent,
        MPASSITAgent,
    )
    from chiltepin.agents.plots import PlotAgent
    from chiltepin.agents.upp import UPPAgent
    from chiltepin.agents.wps import WPSAgent

    spec, settings = read_case(case_file, root)
    platform = chiltepin.configure.parse_file(str(platform_file))
    experiment_dir = spec["experiment"]
    # The agents' own Parsl runs, where they run
    runinfo = os.path.join(experiment_dir, "runinfo")
    # The agents run on the platform's agents resource, which holds one worker
    # for each, or here
    agent_executor = dict(platform.get("agents", {"provider": "localhost"}))
    agent_executor["max_workers_per_node"] = max(
        int(agent_executor.get("max_workers_per_node", AGENTS)), AGENTS
    )
    remote = "endpoint" in agent_executor
    if remote and root is None:
        raise SystemExit(
            "The platform's agents run on an endpoint, so give --root, where this "
            "directory is there"
        )
    # The controller's own Parsl run, here
    controller = HERE / "runs" / f"{case_file.stem}-controller"
    controller.mkdir(parents=True, exist_ok=True)

    instead = platform.get("agent_resources", {})

    def resources(
        agent: str, names: tuple[str, ...], extra: list[str] | tuple[str, ...] = ()
    ) -> dict[str, Any]:
        chosen = {}
        for name in names:
            # The platform's resource the agent uses under this name
            source = instead.get(agent, {}).get(name, name)
            if source not in platform:
                raise SystemExit(
                    f"The {agent} agent's {name} resource is {source}, which the "
                    "platform does not define"
                )
            resource = dict(platform[source])
            if name in ("compute", "mpi"):
                resource["environment"] = list(resource.get("environment", [])) + list(
                    extra
                )
            chosen[name] = resource
        return chosen

    workflow = Workflow({"agent-executor": agent_executor}, run_dir=str(controller))
    with workflow:
        runtime = AgentRuntime(workflow)
        async with await runtime.manager() as manager:

            async def start(name, agent, names, extra=(), **kwargs):
                print(f"Launching the {name} agent", flush=True)
                return await manager.launch(
                    agent,
                    executor="agent-executor",
                    kwargs={**settings.get(name, {}), **kwargs},
                    agent_workflow_config=resources(name, names, extra=extra)
                    if names
                    else None,
                    agent_workflow_run_dir=os.path.join(runinfo, name),
                )

            upp_env = platform.get("upp_environment", [])
            handles = {
                "mesh_agent": await start("mesh", MeshAgent, ("service", "compute")),
                "input_data_agent": await start("data", InputDataAgent, ("service",)),
                "wps_agent": await start("wps", WPSAgent, ("service", "compute")),
                "model_agent": await start(
                    "model", ModelAgent, ("service", "compute", "mpi")
                ),
                "mpassit_agent": await start(
                    "mpassit", MPASSITAgent, ("service", "compute", "mpi")
                ),
                "upp_agent": await start(
                    "upp", UPPAgent, ("service", "compute", "mpi"), extra=upp_env
                ),
                "plot_agent": await start("plots", PlotAgent, ("service", "compute")),
            }
            experiment = await start("experiment", ExperimentAgent, (), **handles)
            started = time.monotonic()
            where = "on the platform" if remote else "here"
            print(
                f"Running {case_file.name} in {experiment_dir}, with the agents {where}",
                flush=True,
            )
            try:
                result = await experiment.run_experiment(spec)
            except RuntimeError as e:
                print(
                    f"\nThe experiment failed after {time.monotonic() - started:.0f} s:"
                    f"\n{e}"
                )
                manifest = Path(experiment_dir) / spec["cycle"] / "experiment.json"
                # The manifest is where the agents run
                if not remote and manifest.is_file():
                    summarize(
                        {
                            **json.loads(manifest.read_text()),
                            "manifest": str(manifest),
                            "log": str(manifest.with_name("experiment.log")),
                        }
                    )
                else:
                    print(f"\nManifest: {manifest}")
                return 1
            print(f"\nDone in {time.monotonic() - started:.0f} s\n")
            summarize(result)
            return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("platform", type=Path, help="platform configuration")
    parser.add_argument("case", type=Path, help="case file")
    parser.add_argument(
        "--root",
        help="where this directory is on the platform, if the agents run there",
    )
    args = parser.parse_args(argv)
    return asyncio.run(run(args.platform, args.case, args.root))


if __name__ == "__main__":
    sys.exit(main())
