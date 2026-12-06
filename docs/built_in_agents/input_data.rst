Input Data Agent
================

``chiltepin.agents.data.InputDataAgent`` finds the input data a model run
needs: the initial conditions (ICs) it starts from and the lateral boundary
conditions (LBCs) a limited-area run needs, from a source model such as GFS.
A request names the run's initialization time, or a range of them, what data
it needs and where to stage it. The agent checks the request against its
catalog of sources, lists every file with where it is staged, and asks the
stores that may have each file which of them does.

For the API reference, see :doc:`../api/agents/input_data`.

Requirements
------------

* Chiltepin installed in the agent and task execution environments. The agent
  needs no extra.
* Authentication via ``chiltepin login`` before launching the agent.
* Network access to the Academy Exchange from the agent, and from the
  ``service`` resource to the stores: NOAA's data on Amazon Web Services
  (``noaa-gfs-bdp-pds.s3.amazonaws.com``) and NCEP's NOMADS server
  (``nomads.ncep.noaa.gov``).

Launch Arguments
----------------

``connections``
   Most requests to stores at once, from 1 to 32, by default 4.

``timeout_seconds``
   How long to wait for a store to answer, by default 60 seconds. A store that
   does not answer in time, drops the connection, or answers 429 or a server
   error (5xx) is asked twice more, after 2 and then 4 seconds, or as long as
   its ``Retry-After`` asks, up to a minute, and is then reported as unable to
   say. A slow network may need a longer timeout.

Agent Configuration
-------------------

The agent workflow configuration must contain this resource:

``service``
   Runs the tasks that reach the stores. Its tasks import chiltepin, and need
   internet access to the stores.

For local execution:

.. code-block:: python

   agent_config = {"service": {"provider": "localhost"}}

Requests
--------

A request is a dictionary, which can be written as YAML:

.. code-block:: yaml

   source: GFS               # by default GFS
   grid: 0p25                # by default the source's finest
   yyyymmddhh: 2024060112    # the run's initialization time
   ics_or_lbcs: both         # ics, lbcs or both
   forecast_length: 48       # hours, for LBCs
   lbc_interval_hours: 6     # hours between LBCs
   time_offset_hours: 0      # how much earlier the source's cycle is
   output_path: /path/to/stage
   stores: [aws, nomads]     # by default the source's, in the catalog's order

``ics_or_lbcs`` and ``output_path`` are required, with the run's time. A
global run needs only ``ics``, and a limited-area run ``both``; the caller
knows which it is. ``forecast_length`` and ``lbc_interval_hours`` are needed
for LBCs, and ``forecast_length`` must be a whole number of intervals, so the
last LBC is at the end of the forecast. The times are ``YYYYMMDDHH`` in UTC,
written as text or as a number. The names of the source, its grid and its
stores, and ``ics_or_lbcs``, may be in any case. Any other key raises
``ValueError``.

Several runs, every so many hours, are asked for with ``first_cycle``,
``last_cycle`` and ``cycle_frequency_hours`` in place of ``yyyymmddhh``:

.. code-block:: yaml

   first_cycle: 2024060100
   last_cycle: 2024060312
   cycle_frequency_hours: 12

These are the six runs at 00Z and 12Z from June 1 to June 3. ``last_cycle``
must be a whole number of steps after ``first_cycle``, and a request may have
up to 1000 runs and 10000 files. Each run gets the same data.

Which files a run needs
~~~~~~~~~~~~~~~~~~~~~~~

The files of a run come from the source's cycle ``time_offset_hours`` before
the run's initialization time, so that cycle must be one the source runs, such
as 00Z, 06Z, 12Z or 18Z for GFS. The ICs are that cycle's forecast hour
``time_offset_hours``, valid at the run's start. The LBCs are its forecast
hours from one interval after that to ``time_offset_hours + forecast_length``,
every ``lbc_interval_hours``. For a 12Z run of 48 hours with 6-hourly LBCs:

* With no offset, the ICs are the 12Z cycle's hour 0, and the LBCs its hours 6
  to 48.
* With an offset of 6 hours, the files come from the 06Z cycle: the ICs are its
  hour 6, and the LBCs its hours 12 to 54.

The source's grid must have each of those hours, or the request is refused
with the hours it lacks. GFS's 0.25 degree grid is hourly to hour 120 and
every 3 hours to hour 384, and its 0.5 and 1 degree grids are every 3 hours to
hour 384. So 1-hourly LBCs need the 0.25 degree grid. A cycle that has not
run yet is refused.

The files are staged under ``output_path``, in a directory for each run named
after its initialization time, with the ICs in ``ics`` and the LBCs in
``lbcs``:

.. code-block:: text

   /path/to/stage/2024060112/ics/gfs.t12z.pgrb2.0p25.f000
   /path/to/stage/2024060112/lbcs/gfs.t12z.pgrb2.0p25.f006
   ...

A relative ``output_path``, or one starting with ``~``, is made absolute on
the agent.

Stores
~~~~~~

Each file is looked for in the stores in order, and taken from the first that
has it, so a run's files may come from different stores. A store that cannot
have a cycle is skipped, and the result says why: NOMADS keeps only about the
last 10 days, and GFS on AWS starts with the 2021-01-01 00Z cycle. GFS on AWS
is under ``atmos/`` from GFS v16's first cycle, 2021-03-22 12Z, and the agent
uses the layout of each cycle's time.

A store that answers 404 or 410 does not have the file. A store that cannot
say, because it times out, fails, or refuses with another answer such as the
403 of a server that blocks a client, is reported with its error, so a slow or
blocked store is not taken for one without the file. A store that cannot say
for 3 files in a row is not asked about the rest of the request's files, so a
store that is down costs only those files' retries. Some older cycles on AWS
lack hours the grid has now, such as the 0.25 degree grid's hourly files
before March 2021, and these are found to be missing.

Actions
-------

``resolve_input_data(request, check=True)``
   Returns the files a request needs, without fetching them. The result is the
   request as checked, with its defaults, and ``cycles``, for each run its
   ``cycle``, the ``source_cycle`` its files come from, ``skipped``, the stores
   not tried and why, and ``files``. Each file has its ``role`` (``"ics"`` or
   ``"lbcs"``), ``forecast_hour``, ``valid_time``, ``name``, the ``path`` it
   is staged at, and its ``candidates``, the ``store`` and ``url`` of each
   store that may have it, in order.

   With ``check``, the stores are asked on the ``service`` resource, with HEAD
   requests, which download nothing. Each file then also has the ``store``,
   ``url``, ``size`` in bytes and ``etag`` of the first store that has it, or
   ``missing``, the stores without it, and ``errors``, the stores that could
   not say and why. The result also has ``files``, the number of files,
   ``bytes``, their total size, ``unavailable``, the ``path``, ``missing`` and
   ``errors`` of each file no store was found to have, and ``complete``,
   whether every file was found. A size a store does not give counts as 0.
   Without ``check``, nothing is asked and no resource is needed.

   An invalid request raises ``ValueError`` before any store is asked. A
   missing ``service`` resource, or a task that fails, raises
   ``RuntimeError``.

The catalog
-----------

The sources the agent knows are in its catalog,
``chiltepin/agents/data/catalog.yaml``, adapted from the UFS SRW App's
``data_locations.yml``. For each source it has the hours of the day it runs
at, its grids, each grid's forecast hours and file names, and its stores, each
with the URL of its files, by the cycles each layout holds. Its templates use
the names of SRW's: ``{yyyy}``, ``{mm}``, ``{dd}``, ``{hh}``, ``{yyyymmdd}``,
``{yyyymmddhh}`` and ``{fcst_hr}``, such as ``{fcst_hr:03d}``.

The catalog has GFS, in GRIB2, on these grids, from these stores:

.. list-table::
   :header-rows: 1

   * - Grid
     - Forecast hours
     - Size of a file
   * - ``0p25``
     - hourly to 120, every 3 to 384
     - about 500 MB
   * - ``0p50``
     - every 3 to 384
     - about 150 MB
   * - ``1p00``
     - every 3 to 384
     - about 45 MB

.. list-table::
   :header-rows: 1

   * - Store
     - Cycles
   * - ``aws``
     - from 2021-01-01 00Z
   * - ``nomads``
     - about the last 10 days

Deployment Example
------------------

This example launches the agent and its tasks locally, and lists a day's GFS
data for a 24-hour limited-area run:

.. code-block:: python

   import asyncio

   from chiltepin import AgentRuntime, Workflow
   from chiltepin.agents.data import InputDataAgent

   async def main():
       controller_config = {"agent-executor": {"provider": "localhost"}}
       agent_config = {"service": {"provider": "localhost"}}

       workflow = Workflow(controller_config, run_dir="data-controller-runinfo")
       with workflow:
           runtime = AgentRuntime(workflow)
           async with await runtime.manager() as manager:
               data = await manager.launch(
                   InputDataAgent,
                   executor="agent-executor",
                   agent_workflow_config=agent_config,
                   agent_workflow_run_dir="data-agent-runinfo",
               )
               plan = await data.resolve_input_data(
                   {
                       "yyyymmddhh": "2024060112",
                       "ics_or_lbcs": "both",
                       "forecast_length": 24,
                       "lbc_interval_hours": 6,
                       "grid": "1p00",
                       "output_path": "gfs-data",
                   }
               )
               print(plan["files"], "files,", plan["bytes"], "bytes")
               for file in plan["cycles"][0]["files"]:
                   print(file["path"], file["store"], file["url"])

   asyncio.run(main())
