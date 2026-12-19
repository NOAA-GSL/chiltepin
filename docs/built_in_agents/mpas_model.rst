MPAS Model Agent
================

``chiltepin.agents.mpas.ModelAgent`` builds MPAS-Atmosphere and runs it. MPAS
builds two programs, called cores. ``init_atmosphere`` makes a mesh's static
fields and a run's initial and lateral boundary conditions, and ``atmosphere``
is the forecast model. This agent builds both, with MPAS's CMake build,
downloads the geographical data the static fields are made from, makes a
mesh's static fields, makes a run's initial and lateral boundary
conditions from ungrib's output, and runs forecasts.

For the API reference, see :doc:`../api/agents/mpas_model`.

Requirements
------------

* Chiltepin installed in the agent and task execution environments. The agent
  needs the ``mpas`` extra for ``forecast``, which reads the initial
  conditions' mesh with netCDF4, and no extra for its other actions.
* Authentication via ``chiltepin login`` before launching the agent.
* Network access to the Academy Exchange from the agent, and from the
  ``service`` resource to GitHub, for MPAS's source, its MPAS-Data tables and
  its two physics repositories. The ``service`` resource downloads with
  ``wget`` and unpacks with ``tar``, and needs ``git`` and ``python3`` to check
  the physics repositories out, as `Building MPAS`_ describes.
* On the ``compute`` resource: CMake, ``make``, and C and Fortran compilers,
  MPI and PnetCDF, all of which CMake finds in the resource's environment. It
  needs no network. MPAS's CMakeLists asks for CMake
  3.12 or newer, and the build has been tested with CMake 3.31. MPAS brings
  its own I/O library, SMIOL, so PIO is not needed.
* The directory MPAS is built in at the same path on the agent, the
  ``service`` resource and the ``compute`` resource.
* To make static fields, on the ``mpi`` resource: the modules MPAS was built
  with, and uwtools. The GEOG data directory is at the same path on the agent,
  the ``service`` resource and the ``mpi`` resource, with room for 30 GB.

Launch Arguments
----------------

``mpas_version``
   The MPAS release to build, by default ``"8.4.2"``, the latest when this
   agent was written. Releases before 8.0 are refused. Other 8.x releases may
   build differently, and only 8.4.2 has been tested. The source of 8.4.2 is
   checked against the SHA-256 in the release's notes.

``build_jobs``
   How many compiles the build runs at once, from 1 to 64, by default 4.

``ranks_per_node``
   How many MPI ranks of a run go on each node of the ``mpi`` resource, by
   default all of them on one node.

Agent Configuration
-------------------

The agent workflow configuration must contain these resources:

``service``
   Downloads MPAS. It needs internet access to GitHub, ``git`` and ``python3``.

``compute``
   Builds MPAS. It needs no internet access.

``mpi``
   Runs ``init_atmosphere`` for ``make_static``, ``make_ics`` and
   ``make_lbcs``, and the model for ``forecast``, with MPI through the
   ``$PARSL_MPI_PREFIX`` the resource sets.

For local execution:

.. code-block:: python

   agent_config = {
       "service": {"provider": "localhost"},
       "compute": {"provider": "localhost"},
   }

Actions
-------

``install_mpas(mpas_dir)``
   Downloads MPAS on the ``service`` resource and builds it on the ``compute``
   resource, in ``mpas_dir/<version>``, unless it is built there already. It
   returns a dictionary with the ``prefix`` it is installed in, and the paths
   of its ``init_atmosphere`` and ``atmosphere`` programs. The build's logs
   are in ``mpas_dir/logs``: ``mpas_download.stdout`` and ``.stderr``, and
   ``mpas_build.stdout`` and ``.stderr``. A failed download or build raises
   ``RuntimeError``, naming the log, and keeps the source and data in
   ``mpas_dir/src-<version>`` and ``mpas_dir/data-<version>`` to debug. A ``mpas_dir`` that is not a path
   raises ``ValueError``.

``install_geog(geog_dir, datasets=None)``
   Downloads the geographical data MPAS interpolates to a mesh, on the
   ``service`` resource, into ``geog_dir``, unless it is there. See
   `Geographical Data`_.

``make_static(request, overwrite=False)``
   Makes a mesh's static fields on the ``mpi`` resource. See `Static Fields`_.

``make_ics(request, overwrite=False)``, ``make_lbcs(request, overwrite=False)``
   Make a run's initial and lateral boundary conditions on the ``mpi``
   resource. See `Initial and Lateral Boundary Conditions`_.

``forecast(request, overwrite=False)``
   Runs the model from a run's conditions on the ``mpi`` resource. See
   `Forecasts`_.

Building MPAS
-------------

MPAS is built with its own CMake build, with both cores
(``-DMPAS_CORES=atmosphere;init_atmosphere``). CMake finds the compilers as it
does for any project, from ``FC`` and ``CC`` in the ``compute`` resource's
environment, or by searching ``PATH``, and MPI and PnetCDF through the
environment's modules. So to build with Intel's compilers, load their module
in the resource's ``environment``, or set ``FC`` and ``CC``.

MPAS's CMake would download its MPAS-Data tables, which are the physics tables
the atmosphere core reads, when it is configured. The ``service`` resource
downloads them instead, and the build tells CMake where they are.

MPAS's CMake also runs MPAS's ``checkout_externals`` script each time it is
configured. It clones two more repositories, NCAR's MMM-physics and
NOAA-GSL's UGWP, into the source, and fetches from GitHub again even if they
are already there, so the configure fails on a resource with no internet
access, such as the compute nodes of most clusters. So the ``service``
resource runs ``checkout_externals`` after it unpacks the source, and then
replaces that one script with a script that does nothing, which leaves the
rest of MPAS's source as it was released. The commits of the repositories
``Externals.cfg`` lists are recorded in ``.installed``. The build then needs no
network. This assumes that MPAS's CMake uses ``checkout_externals`` only to
check those repositories out, which has been checked only for 8.4.2, so a newer
release may need the agent changed.

The programs are installed as ``bin/mpas_init_atmosphere`` and
``bin/mpas_atmosphere``, with the shared libraries they need in ``lib``, which
they find through their rpath, and the default namelists, streams and physics
tables in ``share/MPAS``, with the atmosphere core's processed Registry, as
``share/MPAS/atmosphere.Registry.xml``, which tells a forecast what variables
this MPAS has. An install made before the agent kept the Registry is built
again. The MPI and PnetCDF libraries are not copied, so the
resource that runs the programs must have the modules that were loaded for the
build.

``mpas_dir/<version>/.installed``, written last, records the version, the
SHA-256 of the source and of the MPAS-Data tables, the commits of the two
physics repositories, and the Fortran and C compilers CMake found, each with
its ID, version and path:

.. code-block:: text

   MPAS 8.4.2
   sha256 <checksum>
   data sha256 <checksum>
   external physics_mmm <commit>
   external physics_noaa/UGWP <commit>
   fortran GNU 13.4.0 /usr/bin/gfortran
   c GNU 13.4.0 /usr/bin/gcc

An install without it, or without both programs, is built again. One that is
there is reused, whichever compilers are found now, so to build with others,
remove ``mpas_dir/<version>`` or use another ``mpas_dir``. The build takes
a few minutes. Builds of one ``mpas_dir`` by one agent wait for
each other, but two agents must not build in one ``mpas_dir`` at once.

Each experiment can build its own MPAS, in its tools directory, as in
`Deployment Example`_, so the experiment keeps the MPAS it was run with.

Geographical Data
-----------------

``init_atmosphere`` makes static fields by interpolating geographical data to a
mesh. ``install_geog`` downloads UCAR's ``mpas_static`` bundle, which has the
data of the default options: 2.3 GB to download and 30 GB unpacked. Each
download is checked against a SHA-256 the agent knows, and a download that does
not match is removed and fails. ``geog_dir`` has no default, since
experiments can share one, and two installs of one directory must not run at
once.

The agent's ``geog_dir/.installed`` lists the datasets it unpacked, with their
checksums, and ``.downloading`` is there while a download runs. A dataset that
``geog_dir`` already has, such as in a site's copy, is not downloaded: a
dataset is there if its directories have ``index`` files, or its file is
there. After an interrupted download, only the datasets ``.installed`` lists are
there. The logs are in ``geog_dir/logs``.

Some options read optional datasets, which ``datasets`` adds to the bundle:
``modis_landuse_20class_15s``, ``bnu_soiltype_top``, ``topo_ugwp`` and
``ugwp_limb_tau``, which the forecast reads. ``make_static`` installs the ones
its options read, and ``install_geog`` returns the ``geog_dir`` and the
``datasets`` it has.

Failures
--------

When ``init_atmosphere`` or the model fails, each MPI rank that reports an
error writes it to a file of its own, ``log.<program>.NNNN.err``, and the
message of the ``RuntimeError`` is the first of them. The error may not be at
the end of the first rank's log, ``log.<program>.0000.out``, since the first
rank to stop ends the run, so that log's end is used only when no rank wrote
an error.

Static Fields
-------------

``make_static`` reads a mesh, ``<name>.grid.nc``, and writes
``<name>.static.nc`` beside it, which has the grid's variables and the static
fields. It runs ``init_atmosphere`` through uwtools' ``mpas_init`` driver. MPAS
and the data are installed first, together, if they are not installed. The step
runs on one MPI task, as the MPAS user guide says it must, and takes about four
minutes even for a small mesh, since reading the data dominates it and more
tasks would not make that faster. A request has these keys:

``mesh``
   The path of the mesh. A ``<name>.static.nc`` is returned as it is, as
   already made, after a check that it exists, with only the ``static`` file
   and ``reused`` in the result. A path is not resolved, so a link to a
   directory keeps the files beside the link.

``mpas_dir``, ``geog_dir``
   The directories of MPAS and the GEOG data, as for ``install_mpas`` and
   ``install_geog``.

``run_dir``
   The directory ``init_atmosphere`` runs in, such as
   ``<experiment>/meshes/<name>/static``.


``namelist``
   Optionally, ``init_atmosphere`` namelist options, as
   ``{group: {option: value}}``, which override the agent's, except the ones
   the paths set: ``config_init_case``, ``config_geog_data_path`` and
   ``config_block_decomp_file_prefix``, which raise ``ValueError``. The options are
   not checked, by the agent or by uwtools, so an option in the wrong group, or
   a misspelled one, fails in ``init_atmosphere``, which reads the namelist
   first, and the error has its message.

The agent's options are ``config_init_case = 7`` for the static step,
``config_static_interp`` and ``config_native_gwd_static``, and the other steps
of ``init_atmosphere`` off. The options select what the result has and what it
reads:

* ``config_noahmp_static``, which is in ``data_sources`` and is on by default,
  adds the soil composition variables. ``config_native_gwd_static`` adds the
  gravity wave drag variables.
* ``config_landuse_data = "MODIFIED_IGBP_MODIS_NOAH_15s"`` and
  ``config_soilcat_data = "BNU"`` read the optional datasets of 15 arc second
  land use and BNU soil type.
* ``config_native_gwd_gsl_static``, which is in ``preproc_stages``, reads
  ``topo_ugwp`` and makes ``init_atmosphere`` write a second file,
  ``<name>.ugwp_oro_data.nc``, for which the agent defines a second output
  stream.

The files are written beside the mesh under temporary names, whose names start
with a dot, and are renamed once uwtools reports that ``init_atmosphere`` ran
successfully. The run is in a new directory beside ``run_dir``,
which takes its place last, so a run that fails leaves ``run_dir``, the mesh
and its earlier files as they were. A run that is killed leaves its temporary
files and directory, which can be removed.
Requests for one mesh wait for each other.

``<name>.static.json`` records the MPAS version, the options, ``geog_dir``, the
MD5 of the grid and ``run_dir``, and ``run_dir`` has a copy as
``static.json``. A request is reused if the version, options, ``geog_dir`` and
grid match, whatever the ``run_dir``. A ``<name>.static.nc``
with no matching record raises ``FileExistsError``, unless ``overwrite`` is
true, so an earlier file of other options, or of someone else, is not replaced
by chance.

The result has the ``static`` file, the ``grid``, the ``ugwp_oro_data`` file if
the options make one, the ``run_dir``, the ``record`` and ``reused``. A
invalid request or a path too long for MPAS, which keeps paths in 512
characters, raises ``ValueError``.

Initial and Lateral Boundary Conditions
---------------------------------------

``make_ics`` and ``make_lbcs`` run ``init_atmosphere`` on the intermediate files
of a run of the WPS agent's ``ungrib``, which the request names by its
``ungrib.json``. They run through uwtools' ``mpas_init`` driver, which links the
files, as ``init_atmosphere`` reads them. Each runs in a new directory beside
its ``run_dir``, which takes its place once the step has succeeded, so a run
that fails leaves ``run_dir`` as it was. ``run_dir`` gets ``ics.json`` or
``lbcs.json``, which records the MPAS version, the options, and the MD5 of
``ungrib.json`` and of the static file, or, for the boundary conditions, of
``ics.json``, and a request is reused if all of them are the same and the
files are there. The intermediate files must still be there to reuse a run. A failure raises ``RuntimeError`` with ``init_atmosphere``'s
errors, or the end of its log. Both steps take seconds on a small mesh.

``make_ics``
   Interpolates the first-guess fields of the first time of ungrib's output to
   the mesh, with a vertical grid of ``config_nvertlevels`` (by default 55)
   layers, and writes ``init.nc`` in ``run_dir``. The request has these keys:

   ``static``
      The path of the mesh's ``<name>.static.nc``, from ``make_static``.

   ``ungrib``, ``mpas_dir``, ``run_dir``
      The path of ``ungrib.json``, and the directories of MPAS and of the run,
      such as ``<experiment>/<cycle>/make_ics``. Not ``"ics"``, which is
      where the input data agent stages the ICs' GRIB files.

   ``ranks``
      The MPI ranks to run with, by default 1. More ranks need the mesh's
      partition for that many, ``<name>.graph.info.part.<ranks>``, from the mesh
      agent's ``partition_mesh``, and the agent's ``ranks_per_node`` sets how
      many go on each node.

   ``namelist``
      Optionally, ``init_atmosphere`` namelist options, as
      ``{group: {option: value}}``, which override the agent's and are not
      checked. ``config_init_case``, ``config_met_prefix`` and
      ``config_block_decomp_file_prefix`` are set by the agent and raise
      ``ValueError``.

   The result has the ``init`` file, the ``static`` file, the ``run_dir``, the
   ``record`` and ``reused``.

``make_lbcs``
   Interpolates the first-guess fields of every time of ungrib's output to the
   boundary of the mesh, and writes ``lbc.YYYY-MM-DD_HH.00.00.nc`` for each time
   in ``run_dir``. It reads the initial conditions, so its request has ``ics``,
   the ``run_dir`` of ``make_ics``, in place of ``static``. The mesh, the
   partition prefix, the vertical levels, and the first-guess options are
   those of the initial conditions, so the two cannot differ. Use the
   ``ungrib.json`` the initial conditions were made from: only its first time
   is checked against theirs. ``ungrib.json``
   must start at the time of the initial conditions and have a later time, and
   the interval between the files is ``config_fg_interval`` and the output
   interval of the ``lbc`` stream. ``config_nvertlevels`` and
   ``config_fg_interval`` are set by the agent. The other keys are those of
   ``make_ics``, with the same errors. The result has the ``lbcs`` files, in
   time order, the ``ics`` file, the ``run_dir``, the ``record`` and ``reused``.

The agent's options for the initial conditions are ``config_init_case = 7``,
``config_vertical_grid`` and ``config_met_interp`` on, ``config_static_interp``
and ``config_native_gwd_static`` off, since ``make_static`` did them,
``config_input_sst`` off, ``config_frac_seaice`` on, ``config_nvertlevels = 55``,
``config_nfglevels = 38`` and ``config_nfgsoillevels = 4``. ``config_nfglevels``
only has to be at least the levels in the data, the pressure levels and the
surface fields, so 38 is enough for the 34 of GFS at 1, 0.5 and 0.25 degrees.
Others, such as ``config_use_spechumd`` and ``config_extrap_airtemp``, are
MPAS's defaults and can be set with ``namelist``. To blend the terrain at the
boundary of a limited-area mesh with the first guess, set
``{"vertical_grid": {"config_blend_bdy_terrain": True}}``.

Limits of the first version:

* Only GFS data is supported, and the request raises ``ValueError`` for other
  sources. MPAS 8.4.2 could not read RAP or HRRR files made with the Vtables
  the WPS agent has: the pressure-level Vtable has no land/sea mask or soil
  fields, and the native-level files fail in ``init_atmosphere`` on their
  projection.
* The Thompson aerosol climatology, ``QNWFA_QNIFA_SIGMA_MONTHLY.dat``, is not
  used, so ``init_atmosphere`` sets the aerosols to zero, which matters only
  for aerosol-aware Thompson microphysics.
* The surface update file, of the SST and sea ice of a long run, is not made.

Forecasts
---------

``forecast`` runs the model, ``atmosphere``, from the initial conditions of a
run of ``make_ics`` and, on a regional mesh, the boundary conditions of a run
of ``make_lbcs``, through uwtools' MPAS driver. It starts from MPAS's default
namelist, with the request's physics suite, and links the physics tables of
the MPAS install. It writes history files,
``history.YYYY-MM-DD_HH.00.00.nc``, and diagnostics files,
``diag.YYYY-MM-DD_HH.00.00.nc``, in ``run_dir``. History files have the
variables of MPAS's default list and ``zs``, ``dzs`` and ``ter``, the soil
layers' depths and the terrain, which MPASSIT reads, and the variables UPP
reads from MPASSIT's files that MPAS's default lists do not write, such as the
surface roughness and friction velocity, the soil and vegetation types, the
precipitation of each time step, the 3D radar reflectivity and the downward
shortwave radiation. Which MPAS variable is the field UPP reads by a WRF name
is the one thing chosen by hand, in the profile in
``chiltepin.agents.mpas._variables``, a mapping of WRF names to MPAS
variables. The rest comes from the install: it keeps the Registry its build
made, and a forecast asks only for the profile's variables that Registry has
on the cells and the install's own stream lists do not write already, so the
same profile serves any MPAS version, and a version that lacks a variable does
not stop the model. MPAS skips the ones whose physics is not in use. Physics
diagnostics that MPAS computes only at the diagnostics stream's times, such as
the reflectivity, are current at each history time too, since MPASSIT needs a
diagnostics file at each. To find more variables
UPP reads that a Registry has, run ``python -m chiltepin.agents.mpas._variables
<Registry_processed.xml> <INITPOST_MPAS.F> <MPASSIT parm directory>``, which
lists them for review. The files are CDF-5,
written from the start of the forecast every interval, up to the last whole
interval. For a file at the end,
choose a length that is a multiple of the interval: a 4 hour forecast with
6 hourly history writes only the first. The model runs in a new directory beside
``run_dir``, which takes its place once it has succeeded. ``run_dir`` gets
``forecast.json``, which records the MPAS version, the options, the time step,
the intervals, the variables asked of the streams besides MPAS's defaults, the MD5
of ``ics.json`` and ``lbcs.json``, and the files, and a request is reused if all
of them are the same and the files are there. A
failure raises ``RuntimeError`` with the model's errors, or the end of its log. A 6 hour
forecast on a 10 km mesh of 6,000 cells takes about 15 minutes on 4 ranks.

The request has these keys:

``ics``, ``lbcs``
   The ``run_dir`` of ``make_ics``, and of ``make_lbcs``, which a regional mesh
   needs and a global one refuses. The agent tells which a mesh is from the
   boundary cells in ``init.nc``. The boundary conditions must have been made
   from these initial conditions, and must reach the end of the forecast. A
   forecast may end between two of them, since every one is linked.

``mpas_dir``, ``run_dir``, ``ranks``
   As for ``make_ics``, with ``run_dir`` such as
   ``<experiment>/<cycle>/forecast``.

``length_hours``
   The forecast's length, in whole hours.

``history_interval_hours``, ``diagnostics_interval_hours``
   The hours between history files, by default 6, and between diagnostics
   files, by default 1.

``time_step``
   Optionally, the time step, in whole seconds. It must divide 3600, so every
   output time is a step, and must be at most 6 s per kilometer of the mesh's
   finest spacing, ``nominalMinDc``, which the MPAS user guide gives as stable,
   with 1% to spare, since ``nominalMinDc`` is a little under the mesh's
   nominal spacing. Otherwise the request raises ``ValueError`` before any work.
   By default it is the longest that does both, such as 60 s at 10 km and 720 s
   at 120 km.

``physics_suite``
   The physics suite, ``"mesoscale_reference"``, MPAS's default, or
   ``"convection_permitting"``. MPAS suggests ``mesoscale_reference`` (WSM6
   microphysics, new Tiedtke convection, YSU boundary layer) for meshes
   coarser than convection permits, and ``convection_permitting`` (Thompson
   microphysics, scale-aware Grell-Freitas convection, MYNN boundary layer)
   for finer ones and for meshes refined to them. UPP assumes the Thompson
   microphysics for MPAS, so the fields UPP derives from the microphysics of
   a ``mesoscale_reference`` forecast are not valid. Another suite raises
   ``ValueError``.
``geog_dir``
   The GEOG data directory, as for ``install_geog``, which the UGWP
   non-stationary drag needs.

``namelist``
   Optionally, namelist options of ``namelist.atmosphere``, as
   ``{group: {option: value}}``, which override MPAS's defaults and are not
   checked. ``config_dt``, ``config_start_time``, ``config_run_duration``,
   ``config_apply_lbcs``, ``config_block_decomp_file_prefix`` and
   ``config_physics_suite`` are set by the agent and raise ``ValueError``.
   Its schemes override the suite's, such as ``config_microp_scheme``.

The Thompson microphysics reads four tables when the model starts, which
MPAS-Data does not have. So the first forecast of an install whose
microphysics is Thompson's, by its suite or ``config_microp_scheme``, makes
them on the ``compute`` resource with the install's
``mpas_atmosphere_build_tables``, in ``mpas_dir/logs/thompson_tables.*``,
which MPAS says can take up to 20 minutes. They are kept in the install's
``share/MPAS/core_atmosphere`` and linked into each run with its other
tables.

The UGWP gravity wave drag of the physics, which ``namelist`` turns on, reads
files the agent adds streams for:

* ``{"physics": {"config_gwdo_scheme": "bl_ugwp_gwdo"}}`` reads the mesh's
  ``<name>.ugwp_oro_data.nc``, which ``make_static`` makes with
  ``config_native_gwd_gsl_static``. A request raises ``ValueError`` if it is not
  beside the mesh's static file.
* ``{"physics": {"config_ngw_scheme": True}}`` reads ``ugwp_limb_tau.nc`` from
  ``geog_dir``, which is downloaded there if it is not.

The result has the ``history`` and ``diagnostics`` files, in time order, the
``run_dir``, the ``record`` and ``reused``.

Limits of the first version:

* The radiation interval is MPAS's default, 30 minutes, which MPAS suggests
  shortening on fine meshes, with ``namelist``.
* Forecasts do not write restart files or start from them.

Deployment Example
------------------

This example builds MPAS in an experiment directory's ``tools``, with both
agent resources running locally:

.. code-block:: python

   import asyncio

   from chiltepin import AgentRuntime, Workflow
   from chiltepin.agents.mpas import ModelAgent


   async def main():
       controller_config = {"agent-executor": {"provider": "localhost"}}
       local = {"provider": "localhost"}
       workflow = Workflow(controller_config, run_dir="controller-runinfo")
       with workflow:
           runtime = AgentRuntime(workflow)
           async with await runtime.manager() as manager:
               model = await manager.launch(
                   ModelAgent,
                   executor="agent-executor",
                   agent_workflow_config={"service": local, "compute": local},
                   agent_workflow_run_dir="model-agent-runinfo",
               )
               mpas = await model.install_mpas("my-experiment/tools/mpas")
               print(mpas["init_atmosphere"], mpas["atmosphere"])


   asyncio.run(main())
