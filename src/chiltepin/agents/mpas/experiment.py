# SPDX-License-Identifier: Apache-2.0
"""Run an MPAS experiment from end to end, through the agents of its steps."""

import asyncio
import datetime as dt
import logging
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from academy.handle import Handle

from chiltepin.agents import agent_action, chiltepin_agent
from chiltepin.agents._dataflow import Flow
from chiltepin.agents._manifest import Manifest
from chiltepin.agents.mpas import _forecast

if TYPE_CHECKING:
    # Only for the handles' types, so importing this module does not import
    # every agent
    from chiltepin.agents.data import InputDataAgent
    from chiltepin.agents.mpas.mesh import MeshAgent
    from chiltepin.agents.mpas.model import ModelAgent
    from chiltepin.agents.mpas.mpassit import MPASSITAgent
    from chiltepin.agents.plots import PlotAgent
    from chiltepin.agents.upp import UPPAgent
    from chiltepin.agents.wps import WPSAgent

# The keys of an experiment's spec
SPEC_KEYS = frozenset(
    (
        "experiment",
        "cycle",
        "mesh",
        "input_data",
        "geog_dir",
        "length_hours",
        "lbc_interval_hours",
        "history_interval_hours",
        "diagnostics_interval_hours",
        "time_step",
        "physics_suite",
        "ics_ranks",
        "lbcs_ranks",
        "forecast_ranks",
        "mpassit_ranks",
        "upp_ranks",
    )
)
# The keys of the mesh and input data requests the experiment sets itself,
# from the rest of the spec
_MESH_SET = ("prompt",)
_INPUT_DATA_SET = (
    "yyyymmddhh",
    "first_cycle",
    "last_cycle",
    "cycle_frequency_hours",
    "ics_or_lbcs",
    "forecast_length",
    "lbc_interval_hours",
    "output_path",
)
MANIFEST = "experiment.json"
LOG = "experiment.log"


def _logger(path: Path) -> logging.Logger:
    """Return a logger of its own for a run, which adds its events to ``path``, in UTC.

    ``_close()`` removes it when the run ends.

    Parameters
    ----------
    path : Path
        The run's log file, which each line is added to, and whose directory
        is made if it is not there

    Returns
    -------
    logging.Logger
        The run's logger, which writes only to ``path``
    """
    log = logging.getLogger(f"{__name__}.run-{uuid.uuid4().hex}")
    log.setLevel(logging.INFO)
    log.propagate = False
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path)
    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(message)s", "%Y-%m-%dT%H:%M:%SZ"
    )
    formatter.converter = time.gmtime
    handler.setFormatter(formatter)
    log.addHandler(handler)
    return log


# The keys of a step's record that a run's result keeps, without its
# arguments and result, which can be large, such as the paths of every map
_SUMMARY_KEYS = ("state", "needs", "started", "finished", "error")


def _summary(content: dict[str, Any]) -> dict[str, Any]:
    """Return a run's manifest without each step's arguments and result.

    The result of ``run_experiment()`` goes to its caller through the
    exchange, which refuses a message larger than about half a megabyte, as
    the manifest of a long run with many maps is. The manifest keeps them.

    Parameters
    ----------
    content : dict
        The manifest's content

    Returns
    -------
    dict
        The run's ``state``, when it ``started`` and ``finished``, and each
        step's ``state``, ``needs``, ``started``, ``finished`` and ``error``,
        those it has, and ``reused``, if its result says whether it was
    """
    steps = {}
    for name, step in content["steps"].items():
        steps[name] = {key: step[key] for key in _SUMMARY_KEYS if key in step}
        result = step.get("result")
        # Whether the step was reused, which the input data agent's count of
        # reused files is not
        if isinstance(result, dict) and isinstance(result.get("reused"), bool):
            steps[name]["reused"] = result["reused"]
    summary = {
        key: content[key] for key in ("state", "started", "finished") if key in content
    }
    return {**summary, "steps": steps}


def _close(log: logging.Logger) -> None:
    """Close a run's logger, and remove it from the loggers logging keeps.

    Parameters
    ----------
    log : logging.Logger
        The run's logger, as ``_logger()`` made it
    """
    for handler in list(log.handlers):
        log.removeHandler(handler)
        handler.close()
    logging.Logger.manager.loggerDict.pop(log.name, None)


class _ExperimentBehavior:
    """MPAS experiment behavior: running a forecast's steps through their agents.

    ``run_experiment()`` makes a mesh, stages and ungribs its input data, makes
    the mesh's static fields, the initial and lateral boundary conditions, runs
    the forecast, interpolates it with MPASSIT, with a UPP agent, writes
    GRIB2 files from it, and, with a plot agent too, draws maps of them, by
    calling the actions of the mesh, input data, WPS, model, MPASSIT, UPP and
    plot agents, whose handles the agent is launched with.
    """

    def __init__(
        self,
        mesh_agent: "Handle[MeshAgent]",
        input_data_agent: "Handle[InputDataAgent]",
        wps_agent: "Handle[WPSAgent]",
        model_agent: "Handle[ModelAgent]",
        mpassit_agent: "Handle[MPASSITAgent]",
        upp_agent: "Handle[UPPAgent] | None" = None,
        plot_agent: "Handle[PlotAgent] | None" = None,
    ):
        """Initialize the MPAS experiment behavior.

        Parameters
        ----------
        mesh_agent, input_data_agent, wps_agent, model_agent, mpassit_agent
            Handles to a launched ``MeshAgent``, ``InputDataAgent``,
            ``WPSAgent``, ``ModelAgent`` and ``MPASSITAgent``, which run the
            steps
        upp_agent : Handle, optional
            A handle to a launched ``UPPAgent``, which runs the step after
            MPASSIT's. Without one, the experiment ends with MPASSIT.
        plot_agent : Handle, optional
            A handle to a launched ``PlotAgent``, which draws maps of UPP's
            files after UPP's step. Without one, the experiment ends with UPP.

        Raises
        ------
        ValueError
            If it is given a ``plot_agent`` without a ``upp_agent``, whose
            files the maps are drawn from.
        """
        if plot_agent is not None and upp_agent is None:
            raise ValueError(
                "A plot_agent draws maps of UPP's files, so it needs a upp_agent"
            )
        self.mesh_agent = mesh_agent
        self.input_data_agent = input_data_agent
        self.wps_agent = wps_agent
        self.model_agent = model_agent
        self.mpassit_agent = mpassit_agent
        self.upp_agent = upp_agent
        self.plot_agent = plot_agent
        # Runs of one cycle's experiment wait for each other
        self._locks: dict[str, asyncio.Lock] = {}

    def __getstate__(self) -> dict[str, Any]:
        """Return picklable state, without the locks, which cannot be pickled."""
        state = self.__dict__.copy()
        del state["_locks"]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore state, with no locks.

        Parameters
        ----------
        state : dict
            The state ``__getstate__()`` returned
        """
        self.__dict__.update(state)
        self._locks = {}

    @staticmethod
    def _cycle(value: Any) -> str:
        """Return a cycle, checked to be a real time written as ``YYYYMMDDHH``.

        Parameters
        ----------
        value : Any
            The spec's ``cycle``, as it was given

        Returns
        -------
        str
            The cycle, as ``YYYYMMDDHH``

        Raises
        ------
        ValueError
            If it is not a string of ten digits that is a real time.
        """
        if isinstance(value, str) and len(value) == 10 and value.isdigit():
            try:
                dt.datetime.strptime(value, "%Y%m%d%H")
                return value
            except ValueError:
                pass
        raise ValueError(
            f"cycle must be a real time written as YYYYMMDDHH, got {value!r}"
        )

    @staticmethod
    def _hours(spec: dict[str, Any], key: str, default: int | None) -> int:
        """Return a spec's whole number of hours, checked to be positive.

        Parameters
        ----------
        spec : dict
            The experiment's spec
        key : str
            The spec's key of the hours, such as ``"length_hours"``
        default : int or None
            The hours if the spec does not give them, or None if it must

        Returns
        -------
        int
            The hours

        Raises
        ------
        ValueError
            If it is missing and has no default, or is not a positive integer.
        """
        value = spec.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(
                f"{key} must be a positive whole number of hours, got {value!r}"
            )
        return value

    @staticmethod
    def _request(
        spec: dict[str, Any], key: str, set_keys: Sequence[str]
    ) -> dict[str, Any]:
        """Return a copy of a spec's request for a step agent, checked.

        Parameters
        ----------
        spec : dict
            The experiment's spec
        key : str
            The spec's key of the request, such as ``"mesh"``, which is an
            empty request if the spec does not give it
        set_keys : sequence of str
            The keys of the request the experiment sets itself, which the spec
            cannot give

        Returns
        -------
        dict
            A copy of the request, which the experiment can add its keys to

        Raises
        ------
        ValueError
            If it is not a dict, has a key the experiment sets, or is a mesh
            agent's ``prompt``.
        """
        request = spec.get(key, {})
        if not isinstance(request, dict):
            raise ValueError(f"{key} must be a dict, got {type(request).__name__}")
        given = sorted(name for name in set_keys if name in request)
        if key == "mesh" and "prompt" in given:
            # A prompt's mesh may be regional or global, which the experiment
            # must know before the mesh is made
            raise ValueError(
                "mesh cannot be a prompt, since the experiment must know before "
                "the mesh is made whether it is regional. Give a request for the "
                "mesh agent's generate_mesh instead, which the mesh agent's "
                "mesh_config_from_prompt makes from a prompt, as its mesh_config"
            )
        if given:
            raise ValueError(
                f"The experiment sets {', '.join(given)} of {key} from the rest of "
                "its spec, so they cannot be given"
            )
        return dict(request)

    @staticmethod
    def _ranks(spec: dict[str, Any], key: str, default: int) -> int:
        """Return a spec's count of MPI ranks, checked to be positive.

        Parameters
        ----------
        spec : dict
            The experiment's spec
        key : str
            The spec's key of the count, such as ``"forecast_ranks"``
        default : int
            The count if the spec does not give it

        Returns
        -------
        int
            The count

        Raises
        ------
        ValueError
            If it is not a positive integer.
        """
        value = spec.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{key} must be a positive integer, got {value!r}")
        return value

    @staticmethod
    def _path(value: Any, key: str) -> Path:
        """Return a spec's path, made absolute, with ``~`` expanded.

        Parameters
        ----------
        value : Any
            The path, as the spec gives it
        key : str
            The spec's key of the path, which the error names

        Returns
        -------
        Path
            The absolute path

        Raises
        ------
        ValueError
            If it is not a non-empty string.
        """
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty path, got {value!r}")
        return Path(value).expanduser().absolute()

    def _checked(self, spec: Any) -> dict[str, Any]:
        """Return what a spec gives each step, checked.

        Parameters
        ----------
        spec : Any
            The experiment's spec, as ``run_experiment()`` takes it

        Returns
        -------
        dict
            The experiment's ``root``, ``cycle``, ``cycle_dir`` and
            ``geog_dir``, the ``mesh`` and ``input_data`` requests, with what
            the experiment sets in them, the ``ranks`` of each step, whether
            the mesh is ``regional``, the forecast's ``length`` and the
            ``upp_ranks``

        Raises
        ------
        ValueError
            If the spec is invalid.
        """
        if not isinstance(spec, dict):
            raise ValueError(f"The spec must be a dict, got {type(spec).__name__}")
        unknown = sorted(str(key) for key in spec if key not in SPEC_KEYS)
        if unknown:
            raise ValueError(
                f"Unknown spec keys: {', '.join(unknown)}. Valid keys: "
                f"{', '.join(sorted(SPEC_KEYS))}"
            )
        root = self._path(spec.get("experiment"), "experiment")
        cycle = self._cycle(spec.get("cycle"))
        cycle_dir = root / cycle
        geog_dir = self._path(spec.get("geog_dir"), "geog_dir")
        mesh = self._request(spec, "mesh", _MESH_SET)
        name = mesh.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"mesh must have a name, got {name!r}")
        input_data = self._request(spec, "input_data", _INPUT_DATA_SET)
        length = self._hours(spec, "length_hours", None)
        lbc_hours = self._hours(spec, "lbc_interval_hours", 6)
        ranks = {"ics": self._ranks(spec, "ics_ranks", 1)}
        ranks["lbcs"] = self._ranks(spec, "lbcs_ranks", ranks["ics"])
        ranks["forecast"] = self._ranks(spec, "forecast_ranks", 1)
        ranks["mpassit"] = self._ranks(spec, "mpassit_ranks", 1)
        # UPP decomposes the grid itself, so its ranks need no partition of the mesh
        upp_ranks = self._ranks(spec, "upp_ranks", 1)
        if "upp_ranks" in spec and self.upp_agent is None:
            raise ValueError(
                "upp_ranks is for an experiment agent launched with a upp_agent"
            )
        # Checked here too, so a wrong suite does not wait for the steps before
        # the forecast
        if "physics_suite" in spec:
            _forecast.check_suite(spec["physics_suite"])
        # As the mesh agent reads it: a regional block that is None is none
        regional = mesh.get("regional") is not None
        if regional and length % lbc_hours:
            raise ValueError(
                f"length_hours ({length}) must be a whole number of "
                f"lbc_interval_hours ({lbc_hours}) on a regional mesh"
            )
        # The mesh is partitioned for every count the steps run on, and any
        # the request gives. As a list, since a set cannot be sent as JSON.
        given = mesh.get("ranks", [])
        if not isinstance(given, (list, tuple, set, frozenset)) or not all(
            not isinstance(count, bool) and isinstance(count, int) and count > 0
            for count in given
        ):
            raise ValueError(
                f"ranks of mesh must be a list or set of positive integers, "
                f"got {given!r}"
            )
        mesh["ranks"] = sorted({*given, *ranks.values()})
        # The input data agent stages under <output_path>/<yyyymmddhh>, so the
        # root puts the data in the cycle's directory
        input_data.update(
            yyyymmddhh=cycle,
            ics_or_lbcs="both" if regional else "ics",
            output_path=str(root),
        )
        # The input data agent reads the length and interval only to know which
        # boundary conditions to fetch, so a global run, which has none and
        # stages only the initial conditions, gives neither
        if regional:
            input_data.update(forecast_length=length, lbc_interval_hours=lbc_hours)
        return {
            "root": root,
            "cycle": cycle,
            "cycle_dir": cycle_dir,
            "geog_dir": geog_dir,
            "mesh": mesh,
            "input_data": input_data,
            "ranks": ranks,
            "regional": regional,
            "length": length,
            "upp_ranks": upp_ranks,
        }

    @agent_action
    async def run_experiment(self, spec: dict[str, Any]) -> dict[str, Any]:
        """Run an MPAS forecast from end to end, reusing the steps already done.

        The steps run through the agents the experiment agent was launched
        with, each as soon as the steps it needs are done: the mesh and the
        input data at once; the mesh's static fields once the mesh is made, and
        ungrib once the data is staged; the initial conditions once both are
        done; on a regional mesh, the lateral boundary conditions once the
        initial conditions are made; the forecast once its conditions are; and
        MPASSIT's interpolation of the forecast to a regular grid once it is
        done; with a UPP agent, UPP's GRIB2 files once MPASSIT's are written;
        and, with a plot agent, maps of them once they are.
        A step that needs a step that failed, or was skipped, is skipped, and
        the others run to their end. A cancelled run starts no more steps, and
        leaves the running ones to finish in their agents, since their Parsl
        tasks cannot be cancelled. Each step's agent reuses what it has done
        for the same request, so running an experiment again only does the
        steps that are not done. Runs of one cycle wait for each other.

        The experiment's directory has the mesh in ``meshes/<name>``, with its
        static fields beside it, which are made once for the experiment, by a
        run in ``meshes/<name>/static``, and MPAS, WPS, MPASSIT, UPP and the
        maps' layers in ``tools``. The cycle's directory, ``<cycle>``, has the
        input data, in ``ics``, ``lbcs`` and ``input_data.json``, and the runs
        of ``ungrib``, ``make_ics``, ``make_lbcs``, ``forecast``, ``mpassit``,
        ``upp`` and ``plots``. ``<cycle>/experiment.log`` logs each step's
        events as they happen, and each run adds its lines to it.
        ``<cycle>/experiment.json``, the manifest, records the spec and
        each step's state, the steps it needs, its arguments, and its result or
        error, of the latest run, for tools to read.

        Parameters
        ----------
        spec : dict
            * ``experiment``: the experiment's directory
            * ``cycle``: the forecast's start, ``YYYYMMDDHH``
            * ``mesh``: the request for the mesh agent's ``generate_mesh``,
              with a ``name``, which cannot be a ``prompt``. A ``regional`` mesh
              needs lateral boundary conditions. Its ``ranks`` gets
              ``ics_ranks``, ``lbcs_ranks``, ``forecast_ranks`` and
              ``mpassit_ranks``, besides any it gives, so the mesh is
              partitioned for every step.
            * ``input_data``: optionally, the ``source``, ``grid``, ``stores``
              and ``time_offset_hours`` of the input data agent's request,
              whose times and path are set from the rest of the spec. Only GFS
              data is supported, as for ``make_ics``.
            * ``geog_dir``: the GEOG data directory, as for ``install_geog()``
            * ``length_hours``: the forecast's length, in hours
            * ``lbc_interval_hours``: the hours between lateral boundary
              conditions, by default 6, which ``length_hours`` must be a whole
              number of on a regional mesh
            * ``history_interval_hours``, ``diagnostics_interval_hours``,
              ``time_step``, ``physics_suite``: as for the model agent's
              ``forecast``
            * ``ics_ranks``: the MPI ranks of the initial conditions, by
              default 1
            * ``lbcs_ranks``: the MPI ranks of the lateral boundary conditions,
              by default ``ics_ranks``
            * ``forecast_ranks``: the MPI ranks of the forecast, by default 1
            * ``mpassit_ranks``: the MPI ranks of each time MPASSIT
              interpolates, by default 1
            * ``upp_ranks``: the MPI ranks of each time UPP writes, by default
              1, for an experiment with a UPP agent

        Returns
        -------
        dict
            The experiment's ``state``, when it ``started`` and ``finished``,
            and its ``steps``, each with its ``state``, the steps it
            ``needs``, its times, its ``error``, if it failed or was skipped,
            and ``reused``, whether its agent reused what it had done, if its
            result says. ``manifest`` and ``log`` are the paths of
            ``experiment.json``, which also has the spec and each step's
            arguments and result, and ``experiment.log``.

        Raises
        ------
        ValueError
            If the spec is invalid. Each step's agent checks its own request
            when it runs.
        RuntimeError
            If a step fails, the first to, as ``"The <step> step failed:
            ..."``, with the error of the step's agent and a line with the
            paths of the log and manifest, once every step has ended. The log
            and manifest record it.
        asyncio.CancelledError
            If the run is cancelled. The log and manifest record it, and the
            steps that were running finish in their agents.
        """
        checked = self._checked(spec)
        lock = self._locks.setdefault(str(checked["cycle_dir"]), asyncio.Lock())
        async with lock:
            return await self._run(
                spec,
                checked["cycle"],
                checked["cycle_dir"],
                checked["root"],
                checked["mesh"],
                checked["input_data"],
                checked["geog_dir"],
                checked["ranks"],
                checked["regional"],
                checked["length"],
                checked["upp_ranks"],
            )

    @agent_action
    async def spec_from_prompt(
        self,
        prompt: str,
        model: str,
        template: dict[str, Any],
        reasoning_effort: str | None = None,
    ) -> dict[str, Any]:
        """Return the spec of the experiment a prompt describes, with its mesh made.

        The mesh agent reads the prompt for the mesh, with its
        ``mesh_config_from_prompt``, and the input data agent for the times,
        with its ``input_data_request_from_prompt``: the cycle, the forecast's
        length, the hours between boundary conditions, and the data's source
        and grid, if it names them. Both read it with the LLM ``model``, on
        their ``service`` resources. The output interval is read from the
        prompt's words, such as "hourly output" or "output every 3 hours".
        What the prompt does not say comes from the ``template``.

        The mesh is made, and plotted, in the experiment's ``meshes``
        directory, as ``run_experiment`` makes it, so its cells are known: the
        forecast gets a rank for each ``cells_per_rank`` of them, on whole nodes
        of ``cores_per_node`` cores, at least one, but at most a rank for each
        100 cells, and the initial and boundary conditions as many, up to a
        node. ``run_experiment`` of
        the spec then reuses the mesh, and partitions it for the ranks. A mesh
        the spec is changed to is made then, with ranks worked out for this
        one.

        Parameters
        ----------
        prompt : str
            What experiment to run, such as "a 48 hour forecast on a 12 km
            mesh over central Europe from 12 UTC on September 12, 2024, with
            hourly output"
        model : str
            The litellm model string, such as
            ``"bedrock/us.anthropic.claude-sonnet-5-5"``, whose credentials are
            in the environment of the mesh and input data agents' ``service``
            resources
        template : dict
            What the prompt leaves out:

            * ``experiments_dir``: the directory the experiment is made in, as
              ``<experiments_dir>/<the mesh's name>``
            * ``geog_dir``: as the spec's
            * ``input_data``: optionally, the spec's ``input_data``, such as
              its ``stores``, whose ``source``, ``grid`` and
              ``time_offset_hours`` the prompt's replace
            * ``length_hours``, ``lbc_interval_hours``,
              ``history_interval_hours``, ``diagnostics_interval_hours``:
              optionally, as the spec's, for a prompt that does not say them
            * ``time_step``, ``physics_suite``, ``mpassit_ranks``,
              ``upp_ranks``: optionally, as the spec's
            * ``cells_per_rank``: optionally, the forecast's cells a rank, by
              default 800
            * ``cores_per_node``: optionally, the cores of a node of the model
              agent's ``mpi`` resource, whose whole nodes the forecast fills
        reasoning_effort : str, optional
            How much the model reasons before answering, as for the agents'
            prompt actions

        Returns
        -------
        dict
            * ``spec``: the experiment's spec, which ``run_experiment`` takes
            * ``defaults``: the spec's keys the template or a default gave, by
              key, with why
            * ``cells``: the mesh's cells, which the ranks are for
            * ``mesh``: the mesh agent's ``generate_mesh`` result, with the
              mesh's files and plots
            * ``input_data_defaults``: what the input data agent gave, by key,
              with why
            * ``corrected``: why the input data agent's model was asked again,
              as ``input_data_request_from_prompt`` returns it, present only
              then
            * ``fallback`` and ``merged``: as ``mesh_config_from_prompt``
              returns them, present only then

        Raises
        ------
        ValueError
            If an argument is invalid, the prompt cannot be made into a mesh
            or a request for input data, or the spec would be invalid, as when
            the prompt asks for more than one cycle, or for a length that is
            not a whole number of the boundary conditions' interval. The spec
            is checked before the mesh is made.
        RuntimeError
            If the mesh's cells are not known once it is made, or an agent's
            action fails, as the agents raise it.
        """
        from chiltepin.agents.mpas import _experiment_prompt

        for key, value in (("prompt", prompt), ("model", model)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} must be a non-empty string, got {value!r}")
        template = _experiment_prompt.check_template(template)
        options = {"reasoning_effort": reasoning_effort}
        # Both read the prompt at once, each for its part
        read_mesh = self.mesh_agent.mesh_config_from_prompt(prompt, model, **options)
        read_data = self.input_data_agent.input_data_request_from_prompt(
            prompt, model, **options
        )
        meshed, data = await asyncio.gather(read_mesh, read_data)
        mesh = {**meshed["mesh_config"], "plot": True}
        name = mesh.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"The mesh from the prompt has no name, got {name!r}")
        experiment = self._path(template["experiments_dir"], "experiments_dir") / name
        upp = self.upp_agent is not None
        # The spec is checked before the mesh is made, which can take minutes,
        # with ranks for a mesh of one cell, which the mesh's own replace
        provisional, _ = _experiment_prompt.spec_of(
            prompt, template, mesh, data, 1, str(experiment), upp
        )
        self._checked(provisional)
        made = await self.mesh_agent.generate_mesh(mesh, str(experiment / "meshes"))
        cells = made.get("cells")
        if cells is None:
            raise RuntimeError(
                f"The mesh agent made the mesh {name}, but its cells are not known, "
                "so its ranks cannot be worked out"
            )
        spec, defaults = _experiment_prompt.spec_of(
            prompt,
            template,
            mesh,
            data,
            cells,
            str(experiment),
            upp,
        )
        result: dict[str, Any] = {
            "spec": spec,
            "defaults": defaults,
            "cells": cells,
            "mesh": made,
            "input_data_defaults": data.get("defaults", {}),
        }
        if "corrected" in data:
            result["corrected"] = data["corrected"]
        for key in ("fallback", "merged"):
            if key in meshed:
                result[key] = meshed[key]
        return result

    async def _run(
        self,
        spec: dict[str, Any],
        cycle: str,
        cycle_dir: Path,
        root: Path,
        mesh: dict[str, Any],
        input_data: dict[str, Any],
        geog_dir: Path,
        ranks: dict[str, int],
        regional: bool,
        length: int,
        upp_ranks: int,
    ) -> dict[str, Any]:
        """Run a checked experiment's steps, and log and record their events.

        ``run_experiment()`` checks the spec, and calls this with what it made
        of it, while it holds the cycle's lock.

        Parameters
        ----------
        spec : dict
            The spec, as it was given, which the manifest records
        cycle : str
            The cycle, as ``YYYYMMDDHH``
        cycle_dir : Path
            The cycle's directory, which has its steps, log and manifest
        root : Path
            The experiment's directory
        mesh : dict
            The mesh agent's request, with the steps' counts in its ``ranks``
        input_data : dict
            The input data agent's request, with its times and path set
        geog_dir : Path
            The GEOG data directory
        ranks : dict
            The MPI ranks of the ``ics``, ``lbcs``, ``forecast`` and ``mpassit``
            steps
        regional : bool
            Whether the mesh is regional, so the forecast needs lateral
            boundary conditions
        length : int
            The forecast's length, in hours
        upp_ranks : int
            The MPI ranks of each time UPP writes

        Returns
        -------
        dict
            The run's result, as ``run_experiment()`` returns it

        Raises
        ------
        RuntimeError
            If a step failed, as ``Flow.wait()`` raises it, with the paths of
            the log and manifest added.
        asyncio.CancelledError
            If the run was cancelled.
        """
        meshes = root / "meshes"
        mpas_dir = str(root / "tools" / "mpas")
        manifest = Manifest(cycle_dir / MANIFEST, spec)
        log = _logger(cycle_dir / LOG)
        log.info(f"experiment of {cycle} started")
        flow = Flow(log, manifest)
        try:
            name = mesh["name"]
            made = flow.step(
                "mesh",
                self.mesh_agent.generate_mesh,
                lambda: (mesh, str(meshes)),
            )
            staged = flow.step(
                "input_data",
                self.input_data_agent.fetch_input_data,
                lambda: (input_data,),
            )
            static = flow.step(
                "static",
                self.model_agent.make_static,
                lambda made: (
                    {
                        # The grid, when the mesh has one, so make_static checks
                        # its own record of the static fields
                        "mesh": made.get("grid", made.get("static")),
                        "mpas_dir": mpas_dir,
                        "geog_dir": str(geog_dir),
                        "run_dir": str(meshes / name / "static"),
                    },
                ),
                needs=[made],
            )
            ungrib = flow.step(
                "ungrib",
                self.wps_agent.run_ungrib,
                lambda staged: (
                    {
                        "input_data": str(cycle_dir / "input_data.json"),
                        "run_dir": str(cycle_dir / "ungrib"),
                        "wps_dir": str(root / "tools" / "wps"),
                    },
                ),
                needs=[staged],
            )
            ics = flow.step(
                "ics",
                self.model_agent.make_ics,
                lambda static, ungrib: (
                    {
                        "static": static["static"],
                        "ungrib": ungrib["record"],
                        "mpas_dir": mpas_dir,
                        "run_dir": str(cycle_dir / "make_ics"),
                        "ranks": ranks["ics"],
                    },
                ),
                needs=[static, ungrib],
            )
            conditions = [ics]
            if regional:
                conditions.append(
                    flow.step(
                        "lbcs",
                        self.model_agent.make_lbcs,
                        lambda ics, ungrib: (
                            {
                                "ics": ics["run_dir"],
                                "ungrib": ungrib["record"],
                                "mpas_dir": mpas_dir,
                                "run_dir": str(cycle_dir / "make_lbcs"),
                                "ranks": ranks["lbcs"],
                            },
                        ),
                        needs=[ics, ungrib],
                    )
                )
            forecast = {
                "mpas_dir": mpas_dir,
                "run_dir": str(cycle_dir / "forecast"),
                "length_hours": length,
                "ranks": ranks["forecast"],
            }
            for key in (
                "history_interval_hours",
                "diagnostics_interval_hours",
                "time_step",
                "physics_suite",
            ):
                if key in spec:
                    forecast[key] = spec[key]

            forecast_step = flow.step(
                "forecast",
                self.model_agent.forecast,
                # lbcs comes only on a regional mesh, since a global one has
                # no boundary conditions
                lambda ics, lbcs=None: (
                    {**forecast, "ics": ics["run_dir"]}
                    if lbcs is None
                    else {**forecast, "ics": ics["run_dir"], "lbcs": lbcs["run_dir"]},
                ),
                needs=conditions,
            )
            mpassit_step = flow.step(
                "mpassit",
                self.mpassit_agent.run_mpassit,
                lambda forecast: (
                    {
                        "forecast": forecast["run_dir"],
                        "mpassit_dir": str(root / "tools" / "mpassit"),
                        "run_dir": str(cycle_dir / "mpassit"),
                        "ranks": ranks["mpassit"],
                    },
                ),
                needs=[forecast_step],
            )
            if self.upp_agent is not None:
                upp_step = flow.step(
                    "upp",
                    self.upp_agent.run_upp,
                    lambda mpassit: (
                        {
                            "mpassit": mpassit["run_dir"],
                            "upp_dir": str(root / "tools" / "upp"),
                            "run_dir": str(cycle_dir / "upp"),
                            "ranks": upp_ranks,
                        },
                    ),
                    needs=[mpassit_step],
                )
                if self.plot_agent is not None:
                    flow.step(
                        "plots",
                        self.plot_agent.plot_upp,
                        lambda upp: (
                            {
                                "upp": upp["run_dir"],
                                "plot_dir": str(root / "tools" / "plots"),
                                "run_dir": str(cycle_dir / "plots"),
                            },
                        ),
                        needs=[upp_step],
                    )
            await flow.wait()
            content = manifest.finish("done")
            log.info(f"experiment of {cycle} done")
        except BaseException as e:
            # Steps made before a failure to make the others are ended too
            await flow.cancel()
            state = "cancelled" if isinstance(e, asyncio.CancelledError) else "failed"
            manifest.finish(state)
            log.error(f"experiment of {cycle} {state}")
            if isinstance(e, RuntimeError):
                # A step's failure says where the run's records are, with the
                # error of the step's agent as its cause
                raise RuntimeError(
                    f"{e}\nSee the log, {cycle_dir / LOG}, and the manifest, "
                    f"{manifest.path}."
                ) from e.__cause__
            raise
        finally:
            _close(log)
        return {
            **_summary(content),
            "manifest": str(manifest.path),
            "log": str(cycle_dir / LOG),
        }


@chiltepin_agent()
class ExperimentAgent(_ExperimentBehavior):
    """Deployable agent that runs MPAS experiments through the agents of their steps.

    Parameters
    ----------
    mesh_agent, input_data_agent, wps_agent, model_agent, mpassit_agent
        Handles to a launched ``MeshAgent``, ``InputDataAgent``, ``WPSAgent``,
        ``ModelAgent`` and ``MPASSITAgent``, which run the steps
    upp_agent : Handle, optional
        A handle to a launched ``UPPAgent``, which runs the step after MPASSIT's.
        Without one, the experiment ends with MPASSIT.
    plot_agent : Handle, optional
        A handle to a launched ``PlotAgent``, which draws maps of UPP's files
        after UPP's step, and needs a ``upp_agent``. Without one, the experiment
        ends with UPP.
    """
