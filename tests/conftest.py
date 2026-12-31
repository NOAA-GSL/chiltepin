# SPDX-License-Identifier: Apache-2.0

import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import pytest


def pytest_addoption(parser):
    parser.addoption("--config", action="store")


@pytest.fixture(scope="session")
def config_file(request):
    config_value = request.config.option.config
    if config_value is None:
        pytest.skip()
    return config_value


@pytest.fixture(scope="module")
def mesh_test_directory(config_file, request):
    """Provide a directory for a real MPAS mesh agent test module.

    It is under ``tests/test_output``, which the platform's compute nodes can
    also see, and is named after the test module. It is removed afterwards
    unless a test in the module failed, so the logs remain available for
    debugging.
    """
    failed_before = request.session.testsfailed
    output_dir = Path(__file__).parent.resolve() / "test_output"
    output_dir.mkdir(exist_ok=True)
    module = request.module.__name__.rsplit(".", 1)[-1]
    prefix = module.removeprefix("test_").replace("_", "-") + "-"
    path = Path(tempfile.mkdtemp(prefix=prefix, dir=output_dir))
    yield path
    if request.session.testsfailed == failed_before:
        shutil.rmtree(path, ignore_errors=True)


def agent_logs(logs, limit=4000):
    """Return the end of each log the agent's programs wrote, as one text.

    Each log is cut to its last ``limit`` characters. Empty logs are left out. The
    logs of the programs a request ran, named ``<program>.<id>.*``, come before
    the logs of the installs, which are named ``<tool>_<stage>.*``.
    """
    if not logs.is_dir():
        return ""
    parts = []
    files = sorted(
        logs.iterdir(), key=lambda log: ("_" in log.name.split(".")[0], log.name)
    )
    for log in files:
        if not log.is_file() or log.stat().st_size == 0:
            continue
        text = log.read_text(errors="replace")
        parts.append(f"===== {log} ({log.stat().st_size} bytes) =====\n{text[-limit:]}")
    return "\n".join(parts)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Add the agent's program logs to the report of a real mesh test that fails.

    CI keeps only what a job prints, and the logs of the programs the agent runs,
    such as JIGSAW's, are in the test's directory, which is lost when the job ends.
    They are shown with the failure, right under the error, as "agent program
    logs", ahead of the captured logs.
    """
    outcome = yield
    report = outcome.get_result()
    directory = getattr(item, "funcargs", {}).get("mesh_test_directory")
    if report.failed and directory is not None:
        text = agent_logs(Path(directory) / "work" / "logs")
        if text:
            # First, above the captured Parsl logs, which can be long enough for
            # a viewer of the job's log to cut what follows them
            report.sections.insert(0, ("agent program logs", text))


@pytest.fixture(scope="module")
def launch_mesh_agent(config_file, mesh_test_directory):
    """Return a function that launches a MeshAgent on the platform's resources.

    The agent runs locally and sends its tasks to the platform's ``service`` and
    ``compute`` resources. Each launch has its own run directories, named after
    its ``tag``, and all launches in a module share ``work`` in
    ``mesh_test_directory``, so a later one finds what an earlier one installed.
    ``service_environment`` adds commands to the ``service`` resource's
    environment, such as reading a model's credentials. ``with_mpi`` adds the
    platform's ``mpi`` resource, which global meshes need. Extra keyword
    arguments are passed to the agent, such as tool versions.
    """
    import chiltepin.configure
    from chiltepin import AgentRuntime, Workflow
    from chiltepin.agents.mpas import MeshAgent

    directory = mesh_test_directory

    @asynccontextmanager
    async def launch(tag, service_environment=(), with_mpi=False, **agent_kwargs):
        platform = chiltepin.configure.parse_file(config_file)
        src = Path(__file__).parent.parent.resolve() / "src"
        agent_config = {}
        # The mpi resource is only for tests that run MPI programs, since it
        # starts a block of nodes
        for name in ("service", "compute", *(("mpi",) if with_mpi else ())):
            resource = dict(platform[name])
            resource["environment"] = list(resource.get("environment", [])) + [
                f"export PYTHONPATH={src}${{PYTHONPATH:+:$PYTHONPATH}}"
            ]
            if name == "service":
                resource["environment"] += list(service_environment)
            agent_config[name] = resource
        controller_config = {"agent-executor": {"provider": "localhost"}}
        workflow = Workflow(
            controller_config, run_dir=str(directory / f"runinfo-{tag}")
        )
        with workflow:
            runtime = AgentRuntime(workflow)
            async with await runtime.manager() as manager:
                yield await manager.launch(
                    MeshAgent,
                    executor="agent-executor",
                    kwargs={"work_dir": str(directory / "work"), **agent_kwargs},
                    agent_workflow_config=agent_config,
                    agent_workflow_run_dir=str(directory / f"agent-runinfo-{tag}"),
                )

    return launch


@pytest.fixture(scope="module")
def launch_input_data_agent(config_file, mesh_test_directory):
    """Return a function that launches an InputDataAgent with the platform's service.

    Each launch has its own run directories, named after its ``tag``, in
    ``mesh_test_directory``. ``service_environment`` adds commands to the
    ``service`` resource's environment, such as reading a model's settings.
    Extra keyword arguments are passed to the agent.
    """
    import chiltepin.configure
    from chiltepin import AgentRuntime, Workflow
    from chiltepin.agents.data import InputDataAgent

    directory = mesh_test_directory

    @asynccontextmanager
    async def launch(tag, service_environment=(), **agent_kwargs):
        platform = chiltepin.configure.parse_file(config_file)
        src = Path(__file__).parent.parent.resolve() / "src"
        service = dict(platform["service"])
        service["environment"] = (
            list(service.get("environment", []))
            + [f"export PYTHONPATH={src}${{PYTHONPATH:+:$PYTHONPATH}}"]
            + list(service_environment)
        )
        workflow = Workflow(
            {"agent-executor": {"provider": "localhost"}},
            run_dir=str(directory / f"runinfo-{tag}"),
        )
        with workflow:
            runtime = AgentRuntime(workflow)
            async with await runtime.manager() as manager:
                yield await manager.launch(
                    InputDataAgent,
                    executor="agent-executor",
                    kwargs=agent_kwargs,
                    agent_workflow_config={"service": service},
                    agent_workflow_run_dir=str(directory / f"agent-runinfo-{tag}"),
                )

    return launch


@pytest.fixture(scope="module")
def launch_wps_agent(config_file, mesh_test_directory):
    """Return a function that launches a WPSAgent with the platform's resources.

    The agent's tasks run on the platform's ``service`` resource, for
    downloads, and ``compute``, for the build and ungrib. Each launch has its
    own run directories, named after its ``tag``, in ``mesh_test_directory``.
    Extra keyword arguments are passed to the agent.
    """
    import chiltepin.configure
    from chiltepin import AgentRuntime, Workflow
    from chiltepin.agents.wps import WPSAgent

    directory = mesh_test_directory

    @asynccontextmanager
    async def launch(tag, **agent_kwargs):
        platform = chiltepin.configure.parse_file(config_file)
        src = Path(__file__).parent.parent.resolve() / "src"
        agent_config = {}
        for name in ("service", "compute"):
            resource = dict(platform[name])
            resource["environment"] = list(resource.get("environment", [])) + [
                f"export PYTHONPATH={src}${{PYTHONPATH:+:$PYTHONPATH}}"
            ]
            agent_config[name] = resource
        workflow = Workflow(
            {"agent-executor": {"provider": "localhost"}},
            run_dir=str(directory / f"runinfo-{tag}"),
        )
        with workflow:
            runtime = AgentRuntime(workflow)
            async with await runtime.manager() as manager:
                yield await manager.launch(
                    WPSAgent,
                    executor="agent-executor",
                    kwargs=agent_kwargs,
                    agent_workflow_config=agent_config,
                    agent_workflow_run_dir=str(directory / f"agent-runinfo-{tag}"),
                )

    return launch


@pytest.fixture(scope="module")
def launch_model_agent(config_file, mesh_test_directory):
    """Return a function that launches a ModelAgent with the platform's resources.

    The agent's tasks run on the platform's ``service`` resource, for
    downloads, and ``compute``, for the build. ``with_mpi`` adds the ``mpi``
    resource, where the static step runs. Each launch has its
    own run directories, named after its ``tag``, in ``mesh_test_directory``.
    ``compute_environment`` adds commands to the ``compute`` resource's
    environment. Extra keyword arguments are passed to the agent.
    """
    import chiltepin.configure
    from chiltepin import AgentRuntime, Workflow
    from chiltepin.agents.mpas import ModelAgent

    directory = mesh_test_directory

    @asynccontextmanager
    async def launch(tag, compute_environment=(), with_mpi=False, **agent_kwargs):
        platform = chiltepin.configure.parse_file(config_file)
        src = Path(__file__).parent.parent.resolve() / "src"
        agent_config = {}
        for name in ("service", "compute", *(("mpi",) if with_mpi else ())):
            resource = dict(platform[name])
            resource["environment"] = list(resource.get("environment", [])) + [
                f"export PYTHONPATH={src}${{PYTHONPATH:+:$PYTHONPATH}}"
            ]
            if name == "compute":
                resource["environment"] += list(compute_environment)
            agent_config[name] = resource
        workflow = Workflow(
            {"agent-executor": {"provider": "localhost"}},
            run_dir=str(directory / f"runinfo-{tag}"),
        )
        with workflow:
            runtime = AgentRuntime(workflow)
            async with await runtime.manager() as manager:
                yield await manager.launch(
                    ModelAgent,
                    executor="agent-executor",
                    kwargs=agent_kwargs,
                    agent_workflow_config=agent_config,
                    agent_workflow_run_dir=str(directory / f"agent-runinfo-{tag}"),
                )

    return launch


@pytest.fixture(scope="module")
def launch_mpas_experiment(config_file, mesh_test_directory):
    """Return a function that launches an MPAS ExperimentAgent and its step agents.

    One manager launches the mesh, input data, WPS, model, MPASSIT, UPP and plot
    agents, each with the platform's resources its tasks run on, and an
    ExperimentAgent with their handles, since Parsl allows one loaded
    configuration at a time. The UPP agent's ``compute`` and ``mpi`` resources
    also load the platform's ``upp_environment``, the libraries UPP needs. The
    launch gives a dict of the handles: ``experiment``, ``mesh``, ``data``,
    ``wps``, ``model``, ``mpassit``, ``upp`` and ``plots``. Each agent has its own run
    directory, named after the launch's ``tag``, in ``mesh_test_directory``.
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

    directory = mesh_test_directory

    @asynccontextmanager
    async def launch(tag):
        platform = chiltepin.configure.parse_file(config_file)
        src = Path(__file__).parent.parent.resolve() / "src"

        def resources(*names, extra=()):
            chosen = {}
            for name in names:
                resource = dict(platform[name])
                resource["environment"] = list(resource.get("environment", [])) + [
                    f"export PYTHONPATH={src}${{PYTHONPATH:+:$PYTHONPATH}}"
                ]
                if name in ("compute", "mpi"):
                    resource["environment"] += list(extra)
                chosen[name] = resource
            return chosen

        workflow = Workflow(
            {"agent-executor": {"provider": "localhost", "max_workers_per_node": 8}},
            run_dir=str(directory / f"runinfo-{tag}"),
        )
        with workflow:
            runtime = AgentRuntime(workflow)
            async with await runtime.manager() as manager:

                async def start(name, agent, names, extra=(), **kwargs):
                    return await manager.launch(
                        agent,
                        executor="agent-executor",
                        kwargs=kwargs,
                        agent_workflow_config=resources(*names, extra=extra)
                        if names
                        else None,
                        agent_workflow_run_dir=str(
                            directory / f"agent-runinfo-{tag}-{name}"
                        ),
                    )

                agents = {
                    "mesh": await start(
                        "mesh",
                        MeshAgent,
                        ("service", "compute"),
                        work_dir=str(directory / "work"),
                    ),
                    "data": await start("data", InputDataAgent, ("service",)),
                    "wps": await start("wps", WPSAgent, ("service", "compute")),
                    "model": await start(
                        "model", ModelAgent, ("service", "compute", "mpi")
                    ),
                    "mpassit": await start(
                        "mpassit", MPASSITAgent, ("service", "compute", "mpi")
                    ),
                    "upp": await start(
                        "upp",
                        UPPAgent,
                        ("service", "compute", "mpi"),
                        extra=platform.get("upp_environment", []),
                    ),
                    "plots": await start("plots", PlotAgent, ("service", "compute")),
                }
                agents["experiment"] = await start(
                    "experiment",
                    ExperimentAgent,
                    (),
                    mesh_agent=agents["mesh"],
                    input_data_agent=agents["data"],
                    wps_agent=agents["wps"],
                    model_agent=agents["model"],
                    mpassit_agent=agents["mpassit"],
                    upp_agent=agents["upp"],
                    plot_agent=agents["plots"],
                )
                yield agents

    return launch
