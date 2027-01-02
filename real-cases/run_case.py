# SPDX-License-Identifier: Apache-2.0
"""Run a real MPAS case from end to end: mesh, data, WPS, model, MPASSIT, UPP, maps.

Launches the built-in agents with a platform's resources, and an experiment
agent with their handles, runs the case's experiment, and prints where its maps
are. Running a case again reuses every step it has done, so a run that fails
or is stopped can be run again to go on from where it ended.

Usage::

    python run_case.py PLATFORM CASE [--root ROOT] [--prompt PROMPT] [--spec-only]

PLATFORM is a platform configuration, such as ``platforms/aws-pcluster.yaml``,
with ``service``, ``compute`` and ``mpi`` resources and a ``upp_environment``.
Its ``agent_resources`` can give an agent another of its resources under a
resource's name, such as ``{"upp": {"mpi": "mpi-small"}}`` for UPP's MPI runs
on smaller nodes.
CASE is a case file, such as ``cases/conus-12km.yaml``: the experiment's spec,
as the experiment agent's ``run_experiment`` takes it, and the agents' launch
settings. Relative paths in the case are taken from the case file's directory.

A case of a prompt, such as ``cases/boris-prompt.yaml``, has a ``prompt``, the
LLM ``model`` that reads it, and a ``template`` of what the prompt leaves out,
in place of the spec. The experiment agent's ``spec_from_prompt`` makes the
spec, and the mesh, and the spec is printed, saved beside the controller's
run as ``spec.yaml``, and run. ``--prompt`` runs another prompt with the case's
template, and ``--spec-only`` stops once the spec is made, to look at it. The
platform's ``prompt_environment`` is added to the environment of the mesh and
input data agents' ``service`` resources, which read the prompt, such as a
line that sources the model's credentials, so no other resource gets them.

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
# The template's keys that are paths, for a case of a prompt
TEMPLATE_PATH_KEYS = ("experiments_dir", "geog_dir")
# The keys of a case of a spec, and of a case of a prompt
SPEC_CASE = {"spec", "agents"}
PROMPT_CASE = {"prompt", "model", "template", "agents"}
# The agents that read a case's prompt, on their service resources
PROMPT_READERS = ("mesh", "data")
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
    """Return a case's experiment, and its agents' settings.

    Parameters
    ----------
    path : Path
        The case file
    root : str, optional
        Where this script's directory is on the platform, if not here

    Returns
    -------
    tuple
        The case's ``spec``, or its ``prompt``, ``model`` and ``template``,
        with their paths made absolute, and the agents' settings, by agent,
        with the mesh agent's ``work_dir`` made absolute

    Raises
    ------
    ValueError
        If the file is not a case of a spec or of a prompt, or has an agent's
        setting the agent does not take.
    """
    content = yaml.safe_load(path.read_text())
    keys = set(content) if isinstance(content, dict) else set()
    if "spec" in keys and keys <= SPEC_CASE:
        case = {"spec": dict(content["spec"])}
        paths, directory = case["spec"], "experiment"
    elif {"model", "template"} <= keys <= PROMPT_CASE:
        case = {
            "prompt": content.get("prompt"),
            "model": content["model"],
            "template": dict(content["template"]),
        }
        paths, directory = case["template"], "experiments_dir"
    else:
        raise ValueError(
            f"{path} must have a spec, or a model, a template and, optionally, a "
            "prompt, and, optionally, agents"
        )
    base = case_dir(path, root)
    for key in (*PATH_KEYS, *TEMPLATE_PATH_KEYS):
        if key in paths:
            paths[key] = absolute(base, paths[key])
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
        base, mesh.get("work_dir", os.path.join(paths[directory], "mesh-work"))
    )
    return case, agents


def show_spec(made: dict[str, Any]) -> None:
    """Print a spec ``spec_from_prompt`` made, with what the template gave it."""
    print("\nThe spec from the prompt:\n")
    print(yaml.safe_dump(made["spec"], sort_keys=False))
    print(f"The mesh has {made['cells']} cells")
    given = {**made["input_data_defaults"], **made["defaults"]}
    if given:
        print("\nNot from the prompt:")
        for key, why in given.items():
            print(f"  {key}: {why}")
    for key in ("corrected", "fallback", "merged"):
        if key in made:
            print(f"\n{key}: {made[key]}")
    print(flush=True)


def fits(spec: dict[str, Any], mpi: dict[str, Any]) -> str | None:
    """Return why a spec's MPI runs do not fit the mpi resource's job, if not."""
    cores = int(mpi.get("cores_per_node", 1)) * int(mpi.get("nodes_per_block", 1))
    for key in ("forecast_ranks", "ics_ranks", "lbcs_ranks"):
        if spec.get(key, 1) > cores:
            return (
                f"{key} is {spec[key]}, more than the {cores} cores of the mpi "
                "resource's job. Give the template a larger cells_per_rank, or "
                "the resource a larger nodes_per_block"
            )
    return None


def summarize(result: dict[str, Any]) -> None:
    """Print each step's state and time, and where the maps are.

    ``run_experiment``'s result has no step's result, so the maps are counted
    only from a manifest read here, with each step's result.
    """
    for name, step in result["steps"].items():
        reused = " reused" if step.get("reused") else ""
        print(
            f"{name:12s} {step['state']:9s} {step.get('started', '')} "
            f"{step.get('finished', '')}{reused}"
        )
    plots = result["steps"].get("plots", {}).get("result")
    if not plots and result["steps"].get("plots", {}).get("state") == "done":
        print(f"\nMaps in {Path(result['manifest']).parent / 'plots'}")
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


async def run(
    platform_file: Path,
    case_file: Path,
    root: str | None = None,
    prompt: str | None = None,
    spec_only: bool = False,
) -> int:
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
    prompt : str, optional
        The prompt to run, in place of a case of a prompt's own
    spec_only : bool, optional
        Whether to stop once a case of a prompt's spec is made

    Returns
    -------
    int
        0 if the experiment is done, or its spec made with ``spec_only``, 1 if
        a step failed or the spec does not fit the platform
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

    case, settings = read_case(case_file, root)
    if "spec" in case:
        if prompt is not None or spec_only:
            raise SystemExit("--prompt and --spec-only are for a case of a prompt")
        # The agents' own Parsl runs, where they run
        runinfo = os.path.join(case["spec"]["experiment"], "runinfo")
    else:
        case["prompt"] = prompt if prompt is not None else case["prompt"]
        if not case["prompt"]:
            raise SystemExit(f"{case_file} has no prompt, so give --prompt")
        # The experiment's directory is not known until the mesh is named
        runinfo = os.path.join(
            case["template"]["experiments_dir"], "runinfo", case_file.stem
        )
    platform = chiltepin.configure.parse_file(str(platform_file))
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
    # The prompt's readers' service resources get the model's credentials
    readers = platform.get("prompt_environment", []) if "prompt" in case else []

    def source_of(agent: str, name: str) -> str:
        """Return the platform's resource an agent uses under a name."""
        source = instead.get(agent, {}).get(name, name)
        if source not in platform:
            raise SystemExit(
                f"The {agent} agent's {name} resource is {source}, which the "
                "platform does not define"
            )
        return source

    def resources(
        agent: str, names: tuple[str, ...], extra: list[str] | tuple[str, ...] = ()
    ) -> dict[str, Any]:
        chosen = {}
        for name in names:
            resource = dict(platform[source_of(agent, name)])
            added = list(extra) if name in ("compute", "mpi") else []
            if name == "service" and agent in PROMPT_READERS:
                added = list(readers)
            if added:
                resource["environment"] = list(resource.get("environment", [])) + added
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
            if "spec" in case:
                spec = case["spec"]
            else:
                print(f"Reading the prompt with {case['model']}:\n{case['prompt']}")
                made = await experiment.spec_from_prompt(
                    case["prompt"], case["model"], case["template"]
                )
                spec = made["spec"]
                show_spec(made)
                saved = controller / "spec.yaml"
                saved.write_text(yaml.safe_dump(spec, sort_keys=False))
                print(f"Saved as {saved}", flush=True)
                why = fits(spec, platform[source_of("model", "mpi")])
                if why is not None:
                    print(f"\nThe spec does not fit the platform: {why}")
                    return 1
                if spec_only:
                    return 0
            experiment_dir = spec["experiment"]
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
    parser.add_argument(
        "--prompt", help="the prompt to run, with a case of a prompt's template"
    )
    parser.add_argument(
        "--spec-only",
        action="store_true",
        help="stop once a case of a prompt's spec, and its mesh, are made",
    )
    args = parser.parse_args(argv)
    return asyncio.run(
        run(args.platform, args.case, args.root, args.prompt, args.spec_only)
    )


if __name__ == "__main__":
    sys.exit(main())
