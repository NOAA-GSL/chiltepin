Input Data Agent
================

``chiltepin.agents.data.InputDataAgent`` finds the input data a model run
needs: the initial conditions (ICs) it starts from and the lateral boundary
conditions (LBCs) a limited-area run needs, from a source model: GFS, HRRR or
RAP.
A request names the run's initialization time, or a range of them, what data
it needs and where to stage it. The agent checks the request against its
catalog of sources, lists every file with where it is staged, asks the stores
that may have each file which of them does, and can then stage the files:
download or copy each one, check it, and list them in a manifest for the
steps that read them. A request can also be a prompt, such as "data to
initialize a 48 hour limited-area forecast at 12Z yesterday", read by an LLM,
as described in `Requests from Prompts`_.

For the API reference, see :doc:`../api/agents/input_data`.

Requirements
------------

* Chiltepin installed in the agent and task execution environments. The agent
  needs no extra.
* Authentication via ``chiltepin login`` before launching the agent.
* Network access to the Academy Exchange from the agent, and from the
  ``service`` resource to the stores: NOAA's data on Amazon Web Services
  (``noaa-gfs-bdp-pds``, ``noaa-hrrr-bdp-pds`` and ``noaa-rap-pds``, each
  ``.s3.amazonaws.com``) and NCEP's NOMADS server (``nomads.ncep.noaa.gov``).
* For requests from prompts, the ``llm`` extra on the ``service`` resource,
  where prompts are read, network access there to the model's provider, and
  the model's credentials in its environment, as for the MPAS mesh agent's
  prompts:

  .. code-block:: console

     $ pip install "chiltepin[llm]"

  A prompt that names a time zone other than UTC needs the time zone database,
  which Linux systems have, and the ``tzdata`` package gives others.
* To stage files, write access to ``output_path`` on the ``service``
  resource, and enough space there, which ``resolve_input_data`` reports as
  ``bytes`` before anything is staged.

Launch Arguments
----------------

``connections``
   Most requests to stores, and downloads, at once, from 1 to 32, by default
   4. On a slow link, one or two downloads may use all of it, and more do not
   finish sooner. On an HPC system, more may, since a store limits each
   connection.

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
   Runs the tasks that reach the stores and stage the files. Its tasks import
   chiltepin, and need internet access to the stores, write access to
   ``output_path``, and read access to the paths of stores on disk. The steps
   that read the files, such as ``ungrib``, must see ``output_path`` at the
   same path.

For local execution:

.. code-block:: python

   agent_config = {"service": {"provider": "localhost"}}

Requests
--------

A request is a dictionary, which can be written as YAML:

.. code-block:: yaml

   source: GFS               # GFS, HRRR or RAP, by default GFS
   grid: 0p25                # the source's grid or product, by default the catalog's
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
written as text or as a number. ``grid`` names one of the source's grids, or
for HRRR and RAP its products, as `The catalog`_ lists them. The names of the
source, its grid and its stores, and ``ics_or_lbcs``, may be in any case. Any other key raises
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
the run's initialization time, so that cycle must be one the source runs:
00Z, 06Z, 12Z or 18Z for GFS, and every hour for HRRR and RAP. The ICs are that cycle's forecast hour
``time_offset_hours``, valid at the run's start. The LBCs are its forecast
hours from one interval after that to ``time_offset_hours + forecast_length``,
every ``lbc_interval_hours``. For a 12Z run of 48 hours with 6-hourly LBCs:

* With no offset, the ICs are the 12Z cycle's hour 0, and the LBCs its hours 6
  to 48.
* With an offset of 6 hours, the files come from the 06Z cycle: the ICs are its
  hour 6, and the LBCs its hours 12 to 54.

The source's grid must have each of those hours at that cycle, or the request
is refused with the hours it lacks. GFS's 0.25 degree grid is hourly to hour
120 and every 3 hours to hour 384, and its 0.5 and 1 degree grids are every 3
hours to hour 384, so 1-hourly LBCs need the 0.25 degree grid. HRRR and RAP
are hourly, and run longer at some hours of the day: HRRR to hour 48 from 00,
06, 12 and 18Z and to 18 otherwise, and RAP to hour 51 from 03, 09, 15 and 21Z
and to 21 otherwise. So a 24-hour RAP run at 12Z can take its files from the
09Z cycle, with a ``time_offset_hours`` of 3. A cycle that has not run yet is
refused.

The caller chooses a source that covers its mesh: GFS is global, RAP covers
North America and HRRR the contiguous United States.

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
last 10 days of GFS and 2 days of HRRR and RAP, and AWS starts with GFS's
2021-01-01 00Z cycle, HRRR's 2014-07-30 00Z and RAP's 2021-02-22 00Z. GFS on
AWS is under ``atmos/`` from GFS v16's first cycle, 2021-03-22 12Z, and the
agent uses the layout of each cycle's time.

A request can also have stores of its own, such as a mirror or an archive on
disk, in ``stores``, before, after or in place of the catalog's:

.. code-block:: yaml

   stores:
     - name: archive
       path: /data/gfs/{yyyy}/{yyyymmddhh}
       file_names: ["gfs.{yyyymmddhh}.f{fcst_hr:03d}.grib2"]
     - aws
     - url: https://mirror.example.org/gfs.{yyyymmdd}/{hh}

A store of your own has a ``url``, starting with ``http://`` or
``https://``, or a ``path``, absolute or starting with ``~``, of the directory
a cycle's files are in. It may have ``file_names``, the names of a forecast
hour's files there, one for each file the catalog's grid has, by default the
catalog's names. Its templates use the catalog's names, filled with the
source's cycle and forecast hour, and its ``name`` is ``store <n>`` unless it
gives one. Files are staged under the catalog's names wherever they come from.
A path starting with ``~`` is made absolute on the agent, and is read on the
``service`` resource, and a file there is copied, not linked, so the staged
data does not depend on the archive. A URL may not hold a user name or
password, since URLs are recorded in the result and the manifests. A store of
your own is never skipped, since the agent does not know which cycles it has.

A store that answers 404 or 410 does not have the file. A store that cannot
say, because it times out, fails, or refuses with another answer such as the
403 of a server that blocks a client, is reported with its error, so a slow or
blocked store is not taken for one without the file. A store that cannot say
for 3 files in a row is not asked about the rest of the request's files, so a
store that is down costs only those files' retries. Such a store is not
tried for the download either. Some older cycles on AWS
lack hours the grid has now, such as GFS's 0.25 degree hourly files before
March 2021, and HRRR's hours past 15 in 2015, when its forecasts were shorter.
These are found to be missing.

Actions
-------

``resolve_input_data(request, check=True)``
   Returns the files a request needs, without fetching them. The result is the
   request as checked, with its defaults, and ``cycles``, for each run its
   ``cycle``, the ``source_cycle`` its files come from, ``skipped``, the stores
   not tried and why, and ``files``. Each file has its ``role`` (``"ics"`` or
   ``"lbcs"``), ``forecast_hour``, ``valid_time``, ``name``, ``format``, such as
   ``"grib2"``, the ``path`` it is staged at, and its ``candidates``, the
   ``store`` and the ``url``, or the ``source_path`` of a store on disk, of
   each store that may have it, in order.

   With ``check``, the stores are asked on the ``service`` resource, with HEAD
   requests, which download nothing, or by looking on disk. Each file then also
   has the ``store``, ``url`` or ``source_path``, ``size`` in bytes and
   ``etag`` of the first store that has it, or
   ``missing``, the stores without it, and ``errors``, the stores that could
   not say and why. The result also has ``files``, the number of files,
   ``bytes``, their total size, ``unavailable``, the ``path``, ``missing`` and
   ``errors`` of each file no store was found to have, and ``complete``,
   whether every file was found. A size a store does not give counts as 0.
   Without ``check``, nothing is asked and no resource is needed.

   An invalid request raises ``ValueError`` before any store is asked. A
   missing ``service`` resource, or a task that fails, raises
   ``RuntimeError``.

``fetch_input_data(request, overwrite=False, allow_incomplete=False)``
   Stages the files a request needs, on the ``service`` resource, as described
   in `Staging`_. The request is resolved, and its stores asked, as
   ``resolve_input_data`` does. The result is ``resolve_input_data``'s, where
   each file also has its ``status``: ``"downloaded"``, ``"copied"``,
   ``"reused"`` or ``"failed"``. A file that was staged has the ``store`` and
   ``url`` or ``source_path`` it came from, its ``size``, and ``md5``, the MD5
   it was checked against when it was downloaded, or ``null``. One that failed
   has ``errors``, by store. Each run has its ``manifest``, the path of its ``input_data.json``.
   The result has ``downloaded``, ``copied`` and ``reused``, how many files
   were, ``bytes_staged``, the bytes downloaded or copied now, ``unavailable``,
   the ``path`` and ``errors`` of each file that failed, and ``complete``.

   ``overwrite`` stages every file again, even one already staged.

   If a file cannot be staged, the others are staged, the manifests written,
   and then ``RuntimeError`` is raised, naming the files and why and the
   manifests of the runs they are in, so a workflow stops before a step that
   needs them. Asked again, only the files
   that are missing are staged. With ``allow_incomplete``, the result is
   returned instead, with ``complete`` false.

   An invalid request, or an ``overwrite`` or ``allow_incomplete`` that is not
   ``True`` or ``False``, raises ``ValueError`` before any store is asked.

``input_data_request_from_prompt(prompt, model, reasoning_effort=None)``
   Returns the request a prompt describes, without asking the stores, as
   ``{"request": ..., "defaults": ...}``, with ``corrected`` if the model was
   asked again, as described in
   `Requests from Prompts`_. The request has no ``output_path``: add one to
   pass it to ``resolve_input_data`` or ``fetch_input_data``. An invalid
   argument, or a prompt the model's answers make no request of, raises
   ``ValueError``. A missing ``service`` resource or ``llm`` extra, or a model
   that cannot be reached or gives no valid answer, raises ``RuntimeError``.

Requests from Prompts
---------------------

A request can be a prompt instead, with the model that reads it:

.. code-block:: python

   result = await data.fetch_input_data(
       {
           "prompt": "RAP data for a 12 hour limited-area forecast starting at "
           "06Z yesterday, with boundaries every 3 hours, on the awip32 grid",
           "model": "bedrock/us.anthropic.claude-sonnet-5-5",
           "output_path": "/path/to/stage",
       }
   )
   result["request"]   # The request the prompt became
   result["defaults"]  # What the prompt did not say, and what it was given

``resolve_input_data`` and ``fetch_input_data`` both take one, with
``output_path`` and optionally ``reasoning_effort``, as for the MPAS mesh
agent's prompts. Any of a request's own keys given with the prompt, such as
``stores`` or ``ics_or_lbcs``, replace what the model reads. If the caller
gives any of the run's times, ``yyyymmddhh``, ``first_cycle``,
``last_cycle`` or ``cycle_frequency_hours``, the model's time is not used.
``input_data_request_from_prompt`` only reads a prompt.

The model reads the prompt on the ``service`` resource, and says what it asks
for: the source, grid or product, whether the run needs ICs, LBCs or both, its
length, the interval between LBCs, the offset, and when it starts. It does not
compute dates. It copies the day as the prompt says it, in one of these forms:

* ``today``, ``yesterday``, ``tomorrow``, or ``the day before yesterday``
* ``N days ago`` or ``in N days``, with N in digits, up to 36500, or a word up
  to ten
* a date, as ``YYYY-MM-DD``
* ``last``, ``this`` or ``next`` and a weekday, such as ``last tuesday``: the
  latest before today, the one in today's week, which starts on Monday, or
  the first after today. A weekday alone is the last.

and the hour, in the time zone the prompt names, by its IANA name, such as
``America/Denver`` for "Mountain time", or UTC if it names none. The agent
works out the day from its current time, in that time zone, so "6 am
Mountain time yesterday" is yesterday in Denver, and the hour in UTC. A time
that is not on a UTC hour, as in a time zone a half hour from UTC, is refused,
since a cycle is on the hour. An hour the clocks skip when daylight saving
time starts, such as 02:00, is the hour after it, and one that happens twice
when it ends is the first, which ``defaults`` reports. Several runs, such as
"every 12 hours from June 1 to June 3", are a first and a last day and hour,
and the hours between them, counted in UTC.

What the prompt does not say is given a default, and the result's
``defaults`` says which and why:

* ICs and LBCs, ``both``, if it does not say whether the run is global or
  limited-area. LBCs need the forecast's length, so a prompt that does not
  say it is refused, asking for it or for a global run.
* LBCs every 6 hours, if it asks for them without saying how often
* hour 00, if it names no hour, as ``hour``, or ``last_hour`` for the last of
  several runs, which also report an hour daylight saving time changed
* daily runs, if it asks for several without saying how often

Then the request is checked as any request is. One that cannot be made, such
as a 24-hour RAP run from 12Z, whose forecasts end at hour 21, is told to the
model, which is asked once more, and can then give a ``time_offset_hours`` of
3, for the 09Z cycle. The result's ``corrected`` then says why the first
answer could not be used, since the second may differ from what the prompt
asked. If the second answer cannot be made either, the prompt is refused with
both reasons. "Tomorrow" is refused as a cycle that has not run yet. What the
model reads that the prompt says, such as a time offset, is in the
``request``, and only what the agent chose is in ``defaults``.

A model on a CPU can take minutes to read a prompt, so it may take up to 5
minutes to answer.

Staging
-------

Each file is staged on its own, at most ``connections`` at once:

* It is written to ``<path>.part``, and renamed to its path only when it is
  complete and checked, so a file the agent puts at its path is whole.
* It is checked to have the size its store gives, the MD5 its store gives, if
  it gives one, and, for GRIB2, to start with ``GRIB`` and end with ``7777``.
  AWS gives each file's MD5 as its ETag, and NOMADS gives none.
* A download that is cut off is resumed from where it stopped, with an HTTP
  range request. One that fails is tried again after 2 and then 4 seconds,
  and fails after 3 attempts in a row that get no more of the file, so a slow
  link that is cut off often but makes progress each time finishes. A
  download is tried at most 50 times in all. A ``.part`` left by an earlier
  request that stopped is resumed too, and one already of the store's size is
  not downloaded again. A server that sends the whole file again is fine.
* A download that was resumed, and is complete but fails its checks, is
  downloaded again from the start, once, since its ``.part`` may have been of
  another file. One that was not resumed fails.
* If a file cannot be staged from its store, it is tried at the next store
  that has it.
* A file already staged is kept if it has its store's size, or, if no store
  has it now, as when NOMADS has dropped its cycle, the size its manifest
  records, and passes its format's check. Its MD5 is not read again, since
  that reads every file, so its ``md5`` is the one its manifest records it was
  checked against, if the manifest has it from the same store, or ``null``.
* An error staging one file, such as a full disk, fails that file. The others
  are staged, and the manifests written.

Each run's directory gets ``input_data.json``, written last, and whole or not
at all. It is named after the agent, since the steps after it, such as
``ungrib``, work in the same run directory and write their own. It lists every file staged in the directory: a request keeps the
entries an earlier one wrote for files it does not ask for, such as the ICs
when it asks only for LBCs. It has the latest request as checked, the run's
``cycle`` and ``source_cycle``, ``complete``, whether no file listed failed,
and its ``files``, ICs first, each with its ``role``, ``forecast_hour``,
``valid_time``, ``name``, ``format``, ``path``, ``source_cycle``,
``status``, and where it came from and its ``size`` and ``md5``, or the
``errors`` that kept it from being staged:

.. code-block:: json

   {
     "source": "GFS",
     "grid": "1p00",
     "ics_or_lbcs": "both",
     "time_offset_hours": 0,
     "output_path": "/path/to/stage",
     "stores": ["aws", "nomads"],
     "forecast_length": 6,
     "lbc_interval_hours": 6,
     "cycle": "2024060112",
     "source_cycle": "2024060112",
     "complete": true,
     "files": [
       {
         "role": "ics",
         "forecast_hour": 0,
         "valid_time": "2024-06-01T12:00:00Z",
         "name": "gfs.t12z.pgrb2.1p00.f000",
         "format": "grib2",
         "path": "/path/to/stage/2024060112/ics/gfs.t12z.pgrb2.1p00.f000",
         "source_cycle": "2024060112",
         "status": "downloaded",
         "store": "aws",
         "url": "https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.20240601/12/atmos/gfs.t12z.pgrb2.1p00.f000",
         "size": 42614917,
         "md5": "adc8e061a8822c63c44e5d3e779dfdad"
       }
     ]
   }

Two requests staging into the same directory at once may write the same
``.part`` files, so stage each run's data with one request at a time.

The catalog
-----------

The sources the agent knows are in its catalog,
``chiltepin/agents/data/catalog.yaml``, adapted from the UFS SRW App's
``data_locations.yml``. For each source it has the hours of the day it runs
at, its grids or products, each one's forecast hours, by the hour of the day
where they depend on it, and file names, and its stores, each with the URL of
its files, by the cycles each layout holds. Its templates use
the names of SRW's: ``{yyyy}``, ``{mm}``, ``{dd}``, ``{hh}``, ``{yyyymmdd}``,
``{yyyymmddhh}`` and ``{fcst_hr}``, such as ``{fcst_hr:03d}``.

The catalog has these sources, all in GRIB2, from AWS first, and NOMADS:

.. list-table::
   :header-rows: 1

   * - Source
     - Grid
     - What it is
     - Forecast hours
     - Size of a file
   * - GFS
     - ``0p25`` (default)
     - 0.25 degree, global
     - hourly to 120, every 3 to 384
     - about 500 MB
   * - GFS
     - ``0p50``
     - 0.5 degree, global
     - every 3 to 384
     - about 150 MB
   * - GFS
     - ``1p00``
     - 1 degree, global
     - every 3 to 384
     - about 45 MB
   * - HRRR
     - ``wrfprs`` (default)
     - 3 km, pressure levels
     - hourly, to 48 from 00, 06, 12, 18Z, else 18
     - about 400 MB
   * - HRRR
     - ``wrfnat``
     - 3 km, native levels
     - as ``wrfprs``
     - about 680 MB
   * - RAP
     - ``wrfnat`` (default)
     - 13 km, native levels
     - hourly, to 51 from 03, 09, 15, 21Z, else 21
     - about 300 MB
   * - RAP
     - ``awp130pgrb``
     - 13 km, pressure levels, NCEP grid 130
     - as ``wrfnat``
     - about 17 MB
   * - RAP
     - ``awip32``
     - 32 km, pressure levels, NCEP grid 221
     - as ``wrfnat``
     - about 19 MB

.. list-table::
   :header-rows: 1

   * - Store
     - GFS
     - HRRR
     - RAP
   * - ``aws``
     - from 2021-01-01 00Z
     - from 2014-07-30 00Z
     - from 2021-02-22 00Z
   * - ``nomads``
     - about the last 10 days
     - about the last 2 days
     - about the last 2 days

Which product a run needs depends on what reads it, such as the Vtable of
WPS's ``ungrib``.

Deployment Example
------------------

This example launches the agent and its tasks locally, lists the GFS data of
a 24-hour limited-area run, and stages it:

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
               request = {
                   "yyyymmddhh": "2024060112",
                   "ics_or_lbcs": "both",
                   "forecast_length": 24,
                   "lbc_interval_hours": 6,
                   "grid": "1p00",
                   "output_path": "gfs-data",
               }
               plan = await data.resolve_input_data(request)
               print(plan["files"], "files,", plan["bytes"], "bytes")
               for file in plan["cycles"][0]["files"]:
                   print(file["path"], file["store"], file["url"])
               staged = await data.fetch_input_data(request)
               print(staged["cycles"][0]["manifest"])

   asyncio.run(main())
