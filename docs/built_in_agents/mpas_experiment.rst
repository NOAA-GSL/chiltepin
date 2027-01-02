MPAS Experiment Agent
=====================

``chiltepin.agents.mpas.ExperimentAgent`` runs an MPAS forecast from end to
end. It runs no programs itself: it calls the actions of the agents of each
step, a :doc:`mpas_mesh`, an :doc:`input_data`, a :doc:`wps`, a
:doc:`mpas_model`, an :doc:`mpassit` and, optionally, a :doc:`upp` and a
:doc:`plots`, through their handles, and makes each step's request from
the experiment's spec and the steps before it, so the steps agree on the
mesh, the times and the directories.

For the API reference, see :doc:`../api/agents/mpas_experiment`.

Requirements
------------

* Chiltepin installed in the agent's execution environment. The agent needs
  no extra and no resources of its own.
* Launched mesh, input data, WPS, model and MPASSIT agents, with the
  resources their steps need, as their pages describe. The model agent needs
  the ``mpi`` resource, and the ``mpas`` extra, for its forecast, and the
  MPASSIT agent the ``mpi`` resource, the ``mpas`` extra and ESMF. A UPP
  agent needs the ``mpi`` resource and UPP's libraries, and a plot agent, for
  the last step, the ``plots`` extra.
* The experiment's directory at the same path on every agent and resource.

Launch Arguments
----------------

``mesh_agent``, ``input_data_agent``, ``wps_agent``, ``model_agent``, ``mpassit_agent``
   Handles to a launched ``MeshAgent``, ``InputDataAgent``, ``WPSAgent``,
   ``ModelAgent`` and ``MPASSITAgent``, which the manager that launched them
   gives. They can be
   launched by the same manager, as in `Deployment Example`_.
``upp_agent``
   Optionally, a handle to a launched ``UPPAgent``, which writes GRIB2 files
   from MPASSIT's. Without one, the experiment ends with MPASSIT.
``plot_agent``
   Optionally, a handle to a launched ``PlotAgent``, which draws maps of UPP's
   files, and needs a ``upp_agent``. Without one, the experiment ends with UPP.

Actions
-------

``run_experiment(spec)``
   Runs an experiment. See `Experiments`_.
``spec_from_prompt(prompt, model, template, reasoning_effort=None)``
   Makes an experiment's spec from a prompt, and makes its mesh. See
   `Experiments from Prompts`_.

Experiments
-----------

The spec has these keys:

``experiment``
   The experiment's directory, which the agent lays out as `Experiments`_
   describes.

``cycle``
   The forecast's start, as ``YYYYMMDDHH``.

``mesh``
   The request for the mesh agent's ``generate_mesh``, with a ``name``. It
   cannot be a ``prompt``, since the experiment must know before the mesh is
   made whether it is ``regional``: a regional mesh needs lateral boundary
   conditions, and a global one does not. The mesh agent's
   ``mesh_config_from_prompt`` makes the request from a prompt, as its
   ``mesh_config``. Its ``ranks`` gets ``ics_ranks``, ``lbcs_ranks``,
   ``forecast_ranks`` and ``mpassit_ranks``, besides any it gives, so the mesh
   agent partitions the mesh for every step when it makes it.

``input_data``
   Optionally, the ``source``, ``grid``, ``stores`` and ``time_offset_hours``
   of the input data agent's request. Its cycle, its times, whether it is for
   initial conditions only or for boundary conditions too, and its
   ``output_path``, the experiment's directory, are set from the rest of the
   spec. Only GFS data is supported, as for ``make_ics``.

``geog_dir``
   The GEOG data directory, as for the model agent's ``install_geog``.

``length_hours``, ``lbc_interval_hours``
   The forecast's length, and the hours between lateral boundary conditions,
   by default 6, which the length must be a whole number of on a regional
   mesh.

``history_interval_hours``, ``diagnostics_interval_hours``, ``time_step``, ``physics_suite``
   Optionally, as for the model agent's ``forecast``.

``ics_ranks``, ``lbcs_ranks``, ``forecast_ranks``, ``mpassit_ranks``, ``upp_ranks``
   The MPI ranks of the initial conditions, by default 1, of the lateral
   boundary conditions, by default ``ics_ranks``, of the forecast, by default
   1, of each time MPASSIT interpolates, by default 1, and of each time UPP
   writes, by default 1, which only an agent with a ``upp_agent`` takes. The
   forecast usually has many more than the others. UPP divides its grid among
   its ranks itself, so the mesh is not partitioned for them.

Each step runs as soon as the steps it needs are done, with their results,
so independent branches go on at once:

.. code-block:: text

   mesh ─────────> static ──┐
                            ├──> ics ──> lbcs ──> forecast ──> mpassit ──> upp ──> plots
   input_data ───> ungrib ──┘     │                  ^
                                  └──────────────────┘

* ``mesh``: the mesh, in ``meshes/<name>``.
* ``input_data``: the cycle's GFS files, in ``<cycle>/ics`` and ``<cycle>/lbcs``.
* ``static``: once the mesh is made, its static fields,
  ``meshes/<name>/<name>.static.nc``, beside the mesh, which are made once for
  the experiment by a run in ``meshes/<name>/static``. A downloaded mesh has
  its static fields already.
* ``ungrib``: once the data is staged, the cycle's intermediate files, in
  ``<cycle>/ungrib``. It does not wait for the mesh.
* ``ics``: once the static fields and the intermediate files are made, in
  ``<cycle>/make_ics``.
* ``lbcs``: on a regional mesh, once the initial conditions are made, in
  ``<cycle>/make_lbcs``.
* ``forecast``: once its conditions are made, in ``<cycle>/forecast``.
* ``mpassit``: once the forecast is done, its history times on a regular
  grid, in WRF's form, which UPP reads, in ``<cycle>/mpassit``, on the target
  grid MPASSIT's agent derives from the mesh.
* ``upp``: with a UPP agent, once MPASSIT is done, GRIB2 files of each time,
  in ``<cycle>/upp``.
* ``plots``: with a plot agent, once UPP is done, maps of each time, in
  ``<cycle>/plots``.

MPAS, WPS, MPASSIT and UPP are built in the experiment's ``tools``, and the
plot agent's map layers are kept there. Each step's agent
reuses what it made for the same request, so running an experiment again
does only the steps that are not done, and a rerun after a failure starts
again at the steps that did not finish. Runs of one cycle's experiment by one
agent wait for each other, and runs of other cycles go on at once.

A cancelled ``run_experiment`` starts no more steps, and stops waiting for the
running ones at once, but does not cancel their actions. Their tasks run in
Parsl, which cannot cancel a task, so each running step finishes in its agent,
which keeps the step's locks until it does, and a later run reuses what it
made. The log and manifest record the running steps as ``cancelled``.

Each experiment of a cycle writes two records of its steps:

``<cycle>/experiment.log``
   A line for each event as it happens, with its UTC time: a step waiting for
   the steps it needs, starting, with its arguments, done, or reused, failed,
   with its error, skipped, or cancelled, and the experiment starting and
   ending. Each run of the cycle's experiment adds its lines, so the log keeps
   every run:

   .. code-block:: text

      2024-06-01T12:00:00Z INFO experiment of 2024060112 started
      2024-06-01T12:00:00Z INFO static waiting for mesh
      2024-06-01T12:00:00Z INFO mesh started: [{"resolution": "10km", ...}, ...]
      2024-06-01T12:00:02Z INFO input_data done
      2024-06-01T12:00:02Z INFO ungrib started: [{"input_data": ...}]

``<cycle>/experiment.json``
   The manifest, for tools to read: the spec, the experiment's ``state``,
   ``running``, ``done``, ``failed`` or ``cancelled``, and each step's
   ``state``, the steps it ``needs``, its ``arguments``, its ``result`` or
   ``error``, and when it started and finished. It is written at each event,
   and is of the latest run.
   ``run_experiment`` returns it without the spec and the steps' arguments
   and results, which can be too large to send through the exchange, such as
   the paths of every map of a long run. It has the experiment's ``state``,
   when it started and finished, and each step's ``state``, ``needs``, times
   and ``error``, and ``reused``, whether the step's agent reused what it had
   done, if its result says whether. It also has the paths of both files, as
   ``manifest`` and ``log``, to read the rest from.

An invalid spec raises ``ValueError`` before any step. Each step's agent checks
its own request. When a step fails, the steps that need it are skipped, and
the others run to their end. Then ``RuntimeError`` is raised for the first
step that failed, as ``"The <step> step failed: ..."`` with its agent's
error and the paths of the log and manifest.

The first version runs one cycle, with MPAS's default physics, and gives the
steps no namelist options of their own.

Experiments from Prompts
------------------------

``spec_from_prompt`` makes the spec of the experiment a prompt describes, for
``run_experiment``, such as:

.. code-block:: text

   A 48 hour forecast on a 12 km mesh over central Europe from 12 UTC on
   September 12, 2024, with hourly output

The mesh and input data agents read the prompt at once, with the LLM
``model``, as their ``mesh_config_from_prompt`` and
``input_data_request_from_prompt`` do, on their ``service`` resources, whose
environment must have the model's credentials. The mesh agent gives the mesh,
and the input data agent the cycle, the forecast's length, the hours between
boundary conditions, and the data's source and grid, if the prompt names them.
The hours between outputs, for ``history_interval_hours`` and
``diagnostics_interval_hours``, are read from the prompt's words, such as
"hourly output", "3-hourly output" or "output every 3 hours", the first the
prompt says. An interval of less than an hour, such as "half-hourly output",
is not read. A prompt that asks for runs of several cycles is refused, since an
experiment runs one.

The mesh is then made, and plotted, in the experiment's ``meshes`` directory,
as ``run_experiment`` would make it, so its number of cells is known. The
forecast gets a rank for each ``cells_per_rank`` cells, rounded up. With
``cores_per_node``, that is rounded up to whole nodes, at least one, since the
cores of a node it leaves out go unused, but to no more than a rank for each
100 cells, so a coarse mesh is not spread too thin: that limit is whole nodes
above a node, and the ranks of a mesh too coarse for one. Without
``cores_per_node``, the forecast gets the ranks ``cells_per_rank`` gives. The
initial and boundary conditions get as many ranks, up to a node. ``run_experiment`` of
the spec reuses the mesh and partitions it for the ranks.

The ``template`` gives what the prompt leaves out:

``experiments_dir``
   The directory the experiment is made in, as
   ``<experiments_dir>/<the mesh's name>``.
``geog_dir``
   As the spec's.
``input_data``
   Optionally, the spec's ``input_data``, such as its ``stores``. The
   ``source``, ``grid`` and ``time_offset_hours`` the input data agent gives
   replace the template's.
``length_hours``, ``lbc_interval_hours``, ``history_interval_hours``, ``diagnostics_interval_hours``
   Optionally, as the spec's, for a prompt that does not say them. A global
   run's prompt without a length needs the template's ``length_hours``. The
   input data agent refuses a regional run's prompt without one, since the
   boundary conditions it stages depend on it.
``time_step``, ``physics_suite``, ``mpassit_ranks``, ``upp_ranks``
   Optionally, as the spec's. ``upp_ranks`` goes in the spec only for an
   agent with a ``upp_agent``.
``cells_per_rank``
   Optionally, the forecast's cells for each rank, by default 800.
``cores_per_node``
   Optionally, the cores of a node of the model agent's ``mpi`` resource,
   which the forecast fills. By default the ranks are not rounded to nodes.

It returns a dictionary with:

* ``spec``: the spec, to check, or change, before ``run_experiment``. A
  different mesh in it is made by ``run_experiment``, with the ranks worked
  out for this one.
* ``defaults``: the spec's keys the template or a default gave, with why.
* ``cells``: the mesh's number of cells.
* ``mesh``: the mesh agent's ``generate_mesh`` result.
* ``input_data_defaults``: what the input data agent gave by default, with
  why.
* ``corrected``, ``fallback`` and ``merged``: as the input data and mesh
  agents return them, present only then.

For example, with the agent launched as in `Deployment Example`_:

.. code-block:: python

   made = await experiment.spec_from_prompt(
       "A 48 hour forecast on a 12 km mesh over central Europe from 12 UTC "
       "on September 12, 2024, with hourly output",
       "bedrock/us.anthropic.claude-sonnet-5-5",
       {
           "experiments_dir": "/path/to/experiments",
           "geog_dir": "/path/to/geog",
           "input_data": {"stores": ["aws"]},
           "cores_per_node": 96,
           "mpassit_ranks": 16,
           "upp_ranks": 16,
       },
   )
   print(made["spec"], made["defaults"])
   result = await experiment.run_experiment(made["spec"])

An invalid prompt, model or template raises ``ValueError`` before the prompt
is read. A prompt that cannot be made into a mesh or a request for input data
raises ``ValueError`` too, as does one whose spec ``run_experiment`` would
refuse, such as a length that is not a whole number of the boundary
conditions' interval, which is checked before the mesh is made.
``RuntimeError`` is raised if the mesh's cells are not known once it is made,
or an agent's action fails.

Deployment Example
------------------

This example launches the step agents and the experiment agent with one
manager, from a platform configuration that has ``service``, ``compute`` and
``mpi`` resources:

.. code-block:: python

   import asyncio
   import json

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


   async def main():
       platform = chiltepin.configure.parse_file("platform.yaml")

       def resources(*names):
           return {name: platform[name] for name in names}

       workflow = Workflow({"agent-executor": {"provider": "localhost"}})
       with workflow:
           runtime = AgentRuntime(workflow)
           async with await runtime.manager() as manager:

               async def start(agent, names, **kwargs):
                   return await manager.launch(
                       agent,
                       executor="agent-executor",
                       kwargs=kwargs,
                       agent_workflow_config=resources(*names),
                   )

               experiment = await manager.launch(
                   ExperimentAgent,
                   executor="agent-executor",
                   kwargs={
                       "mesh_agent": await start(
                           MeshAgent, ("service", "compute"), work_dir="mesh-work"
                       ),
                       "input_data_agent": await start(InputDataAgent, ("service",)),
                       "wps_agent": await start(WPSAgent, ("service", "compute")),
                       "model_agent": await start(
                           ModelAgent, ("service", "compute", "mpi")
                       ),
                       "mpassit_agent": await start(
                           MPASSITAgent, ("service", "compute", "mpi")
                       ),
                       "upp_agent": await start(
                           UPPAgent, ("service", "compute", "mpi")
                       ),
                       "plot_agent": await start(PlotAgent, ("service", "compute")),
                   },
               )
               result = await experiment.run_experiment(
                   {
                       "experiment": "/path/to/colorado-experiment",
                       "cycle": "2024060112",
                       "mesh": {
                           "resolution": "10km",
                           "name": "colorado",
                           "regional": {
                               "project_hexes": {
                                   "center_lat": 40.0,
                                   "center_lon": -105.0,
                                   "extent_x_km": 1000,
                                   "extent_y_km": 800,
                               }
                           },
                       },
                       "input_data": {"grid": "0p25"},
                       "geog_dir": "/path/to/geog",
                       "length_hours": 48,
                       "history_interval_hours": 3,
                       "ics_ranks": 8,
                       "forecast_ranks": 64,
                   }
               )
               print(result["state"], result["log"])
               # The manifest has each step's result
               with open(result["manifest"]) as f:
                   steps = json.load(f)["steps"]
               print(steps["forecast"]["result"]["history"])
               print(steps["plots"]["result"]["outputs"])


   asyncio.run(main())
