# SPDX-License-Identifier: Apache-2.0
"""Run an MPAS experiment from end to end, through the agents of its steps."""

from pathlib import Path
from typing import Any, Dict, Optional

from chiltepin.agents import agent_action, chiltepin_agent
from chiltepin.agents._experiment import Manifest
from chiltepin.experiment import Experiment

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
        "ranks",
    )
)
# The keys of the mesh and input data requests the experiment sets itself,
# from the rest of the spec
_MESH_SET = ("forecast_ranks", "prompt")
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


class _ExperimentBehavior:
    """MPAS experiment behavior: running a forecast's steps through their agents.

    ``run_experiment()`` makes a mesh, stages and ungribs its input data, makes
    the mesh's static fields, the initial and lateral boundary conditions, and
    runs the forecast, by calling the actions of the mesh, input data, WPS and
    model agents, whose handles the agent is launched with.
    """

    def __init__(
        self,
        mesh_agent: Any,
        input_data_agent: Any,
        wps_agent: Any,
        model_agent: Any,
    ):
        """Initialize the MPAS experiment behavior.

        Parameters
        ----------
        mesh_agent, input_data_agent, wps_agent, model_agent
            Handles to a launched ``MeshAgent``, ``InputDataAgent``,
            ``WPSAgent`` and ``ModelAgent``, which run the steps
        """
        self.mesh_agent = mesh_agent
        self.input_data_agent = input_data_agent
        self.wps_agent = wps_agent
        self.model_agent = model_agent

    @staticmethod
    def _hours(spec: Dict[str, Any], key: str, default: Optional[int]) -> int:
        """Return a spec's whole number of hours, checked to be positive.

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
    def _request(spec: Dict[str, Any], key: str, set_keys: Any) -> Dict[str, Any]:
        """Return a spec's request for a step agent, without the keys it sets.

        Raises
        ------
        ValueError
            If it is not a dict, or has a key the experiment sets.
        """
        request = spec.get(key, {})
        if not isinstance(request, dict):
            raise ValueError(f"{key} must be a dict, got {type(request).__name__}")
        given = sorted(name for name in set_keys if name in request)
        if key == "mesh" and "prompt" in given:
            # A prompt's mesh may be regional or global, which the experiment
            # must know before the mesh is made
            raise ValueError(
                "mesh cannot be a prompt, since the experiment must know whether "
                "the mesh is regional. Give the mesh agent's request"
            )
        if given:
            raise ValueError(
                f"The experiment sets {', '.join(given)} of {key} from the rest of "
                "its spec, so they cannot be given"
            )
        return dict(request)

    @staticmethod
    def _path(value: Any, key: str) -> Path:
        """Return a spec's path, made absolute.

        Raises
        ------
        ValueError
            If it is not a non-empty string.
        """
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty path, got {value!r}")
        return Path(value).expanduser().absolute()

    @agent_action
    async def run_experiment(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        """Run an MPAS forecast from end to end, reusing the steps already done.

        The steps run through the agents the experiment agent was launched
        with. The mesh is made and the input data staged at the same time, then
        the mesh's static fields made and the data ungribbed at the same time,
        and then the initial conditions made, the lateral boundary conditions
        too on a regional mesh, and the forecast run. Each step's agent reuses
        what it has done for the same request, so running an experiment again
        only does the steps that are not done.

        The experiment's directories are those of ``Experiment``: the mesh in
        ``meshes/<name>``, with its static fields beside it, which are made once
        for the experiment, by a run in ``meshes/<name>/static``; MPAS and WPS in ``tools``; and
        each step of the cycle in ``<cycle>/<step>``. ``<cycle>/experiment.json``
        records the spec and each step's arguments and result, or its error, as
        the experiment runs.

        Parameters
        ----------
        spec : dict
            * ``experiment``: the experiment's directory
            * ``cycle``: the forecast's start, ``YYYYMMDDHH``
            * ``mesh``: the request for the mesh agent's ``generate_mesh``,
              with a ``name``, which cannot be a ``prompt``. A ``regional`` mesh
              needs lateral boundary conditions. ``forecast_ranks`` is set from
              ``ranks``.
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
              ``time_step``: as for the model agent's ``forecast``
            * ``ranks``: the MPI ranks of the initial and boundary conditions
              and of the forecast, by default 1

        Returns
        -------
        dict
            The experiment's manifest: the ``spec``, its ``state``, when it
            ``started`` and ``finished``, and its ``steps``, each with its
            ``arguments``, ``result`` and times. The result also has
            ``manifest``, the path of ``experiment.json``.

        Raises
        ------
        ValueError
            If the spec is invalid. Each step's agent checks its own request
            when it runs.
        RuntimeError
            If a step fails, as ``"The <step> step failed: ..."``, with the
            error of the step's agent. The manifest records it.
        """
        if not isinstance(spec, dict):
            raise ValueError(f"The spec must be a dict, got {type(spec).__name__}")
        unknown = sorted(str(key) for key in spec if key not in SPEC_KEYS)
        if unknown:
            raise ValueError(
                f"Unknown spec keys: {', '.join(unknown)}. Valid keys: "
                f"{', '.join(sorted(SPEC_KEYS))}"
            )
        experiment = Experiment(self._path(spec.get("experiment"), "experiment"))
        cycle = spec.get("cycle")
        if not isinstance(cycle, str):
            raise ValueError(f"cycle must be YYYYMMDDHH, got {cycle!r}")
        cycle_dir = experiment.cycle(cycle)
        geog_dir = self._path(spec.get("geog_dir"), "geog_dir")
        mesh = self._request(spec, "mesh", _MESH_SET)
        name = mesh.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"mesh must have a name, got {name!r}")
        input_data = self._request(spec, "input_data", _INPUT_DATA_SET)
        length = self._hours(spec, "length_hours", None)
        lbc_hours = self._hours(spec, "lbc_interval_hours", 6)
        ranks = spec.get("ranks", 1)
        if isinstance(ranks, bool) or not isinstance(ranks, int) or ranks < 1:
            raise ValueError(f"ranks must be a positive integer, got {ranks!r}")
        regional = "regional" in mesh
        if regional and length % lbc_hours:
            raise ValueError(
                f"length_hours ({length}) must be a whole number of "
                f"lbc_interval_hours ({lbc_hours}) on a regional mesh"
            )
        if ranks > 1:
            mesh["forecast_ranks"] = ranks
        input_data.update(
            yyyymmddhh=cycle,
            ics_or_lbcs="both" if regional else "ics",
            output_path=str(experiment.root),
        )
        if regional:
            input_data.update(forecast_length=length, lbc_interval_hours=lbc_hours)
        mpas_dir = str(experiment.tools / "mpas")
        manifest = Manifest(cycle_dir / MANIFEST, spec)
        made, _ = await manifest.together(
            ("mesh", self.mesh_agent.generate_mesh, (mesh, str(experiment.meshes))),
            ("input_data", self.input_data_agent.fetch_input_data, (input_data,)),
        )
        static, ungrib = await manifest.together(
            (
                "static",
                self.model_agent.make_static,
                (
                    {
                        # The grid, when the mesh has one, so make_static
                        # checks its own record of the static fields
                        "mesh": made.get("grid", made.get("static")),
                        "mpas_dir": mpas_dir,
                        "geog_dir": str(geog_dir),
                        "run_dir": str(experiment.meshes / name / "static"),
                    },
                ),
            ),
            (
                "ungrib",
                self.wps_agent.run_ungrib,
                (
                    {
                        "input_data": str(experiment.input_data(cycle)),
                        "run_dir": str(experiment.step(cycle, "ungrib")),
                        "wps_dir": str(experiment.tools / "wps"),
                    },
                ),
            ),
        )
        ics = await manifest.step(
            "ics",
            self.model_agent.make_ics,
            {
                "static": static["static"],
                "ungrib": ungrib["record"],
                "mpas_dir": mpas_dir,
                "run_dir": str(experiment.step(cycle, "make_ics")),
                "ranks": ranks,
            },
        )
        forecast = {
            "ics": ics["run_dir"],
            "mpas_dir": mpas_dir,
            "run_dir": str(experiment.step(cycle, "forecast")),
            "length_hours": length,
            "ranks": ranks,
        }
        for key in (
            "history_interval_hours",
            "diagnostics_interval_hours",
            "time_step",
        ):
            if key in spec:
                forecast[key] = spec[key]
        if regional:
            lbcs = await manifest.step(
                "lbcs",
                self.model_agent.make_lbcs,
                {
                    "ics": ics["run_dir"],
                    "ungrib": ungrib["record"],
                    "mpas_dir": mpas_dir,
                    "run_dir": str(experiment.step(cycle, "make_lbcs")),
                    "ranks": ranks,
                },
            )
            forecast["lbcs"] = lbcs["run_dir"]
        await manifest.step("forecast", self.model_agent.forecast, forecast)
        return {**manifest.finish(), "manifest": str(manifest.path)}


@chiltepin_agent()
class ExperimentAgent(_ExperimentBehavior):
    """Deployable agent that runs MPAS experiments through the agents of their steps.

    Parameters
    ----------
    mesh_agent, input_data_agent, wps_agent, model_agent
        Handles to a launched ``MeshAgent``, ``InputDataAgent``, ``WPSAgent``
        and ``ModelAgent``, which run the steps
    """
