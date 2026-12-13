MPAS Experiment Agent
=====================

``chiltepin.agents.mpas.ExperimentAgent`` runs an MPAS forecast from end to
end. It runs no programs itself: it calls the actions of the agents of each
step, a :doc:`mpas_mesh`, an :doc:`input_data`, a :doc:`wps` and a
:doc:`mpas_model`, through their handles, and makes each step's request from
the experiment's spec and the steps before it, so the steps agree on the
mesh, the times and the directories.

For the API reference, see :doc:`../api/agents/mpas_experiment`.

Requirements
------------

* Chiltepin installed in the agent's execution environment. The agent needs
  no extra and no resources of its own.
* Launched mesh, input data, WPS and model agents, with the resources their
  steps need, as their pages describe. The model agent needs the ``mpi``
  resource, and the ``mpas`` extra, for its forecast.
* The experiment's directory at the same path on every agent and resource.

Launch Arguments
----------------

``mesh_agent``, ``input_data_agent``, ``wps_agent``, ``model_agent``
   Handles to a launched ``MeshAgent``, ``InputDataAgent``, ``WPSAgent`` and
   ``ModelAgent``, which the manager that launched them gives. They can be
   launched by the same manager, as in `Deployment Example`_.

Actions
-------

``run_experiment(spec)``
   Runs an experiment. See `Experiments`_.

Experiments
-----------

The spec has these keys:

``experiment``
   The experiment's directory, as ``chiltepin.experiment.Experiment`` lays it
   out.

``cycle``
   The forecast's start, as ``YYYYMMDDHH``.

``mesh``
   The request for the mesh agent's ``generate_mesh``, with a ``name``. It
   cannot be a ``prompt``, since the experiment must know before the mesh is
   made whether it is ``regional``: a regional mesh needs lateral boundary
   conditions, and a global one does not. ``forecast_ranks`` is set from ``ranks``, so the mesh is partitioned
   for the forecast.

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

``history_interval_hours``, ``diagnostics_interval_hours``, ``time_step``
   Optionally, as for the model agent's ``forecast``.

``ranks``
   The MPI ranks of the initial and boundary conditions and the forecast, by
   default 1.

The steps run in this order, each with the results of those before it:

1. ``mesh`` and ``input_data``, at the same time: the mesh, in
   ``meshes/<name>``, and the cycle's GFS files.
2. ``static`` and ``ungrib``, at the same time: the mesh's static fields,
   ``meshes/<name>/<name>.static.nc``, beside the mesh, which are made once for
   the experiment by a run in ``meshes/<name>/static``, and the cycle's
   intermediate files, in ``<cycle>/ungrib``. A downloaded mesh has its static
   fields already.
3. ``ics``, in ``<cycle>/make_ics``.
4. ``lbcs``, in ``<cycle>/make_lbcs``, on a regional mesh.
5. ``forecast``, in ``<cycle>/forecast``.

MPAS and WPS are built in the experiment's ``tools``. Each step's agent
reuses what it made for the same request, so running an experiment again
does only the steps that are not done, and a rerun after a failure starts
again at the step that failed.

``<cycle>/experiment.json``, the manifest, records the spec, the experiment's
``state``, ``running``, ``done``, ``failed`` or ``cancelled``, and each step's
``arguments``, its ``result`` or ``error``, and when it started and
finished. It is written whenever a step starts or ends, so it shows how far
an experiment got. ``run_experiment`` returns it, with its path as
``manifest``.

An invalid spec raises ``ValueError`` before any step. Each step's agent checks
its own request. A step that fails raises ``RuntimeError``, as
``"The <step> step failed: ..."`` with its agent's error, once the steps
running with it have ended, and the manifest records it.

The first version runs one cycle, with MPAS's default physics, and gives the
steps no namelist options of their own.

Deployment Example
------------------

This example launches the step agents and the experiment agent with one
manager, from a platform configuration that has ``service``, ``compute`` and
``mpi`` resources:

.. code-block:: python

   import asyncio

   import chiltepin.configure
   from chiltepin import AgentRuntime, Workflow
   from chiltepin.agents.data import InputDataAgent
   from chiltepin.agents.mpas import ExperimentAgent, MeshAgent, ModelAgent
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
                       "ranks": 16,
                   }
               )
               print(result["steps"]["forecast"]["result"]["history"])


   asyncio.run(main())
