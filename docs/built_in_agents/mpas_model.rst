MPAS Model Agent
================

``chiltepin.agents.mpas.ModelAgent`` builds MPAS-Atmosphere and runs it. MPAS
builds two programs, called cores. ``init_atmosphere`` makes a mesh's static
fields and a run's initial and lateral boundary conditions, and ``atmosphere``
is the forecast model. This agent builds both, with MPAS's CMake build,
downloads the geographical data the static fields are made from, and makes a
mesh's static fields.

For the API reference, see :doc:`../api/agents/mpas_model`.

Requirements
------------

* Chiltepin installed in the agent and task execution environments. The agent
  needs no extra.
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
  with, uwtools, and the chiltepin ``mpas`` extra, whose netCDF4 checks the
  files. The GEOG data directory is at the same path on the agent, the
  ``service`` resource and the ``mpi`` resource, with room for 30 GB.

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
   Runs ``init_atmosphere`` for ``make_static``. It is needed only for that,
   and uses MPI through the ``$PARSL_MPI_PREFIX`` the resource sets.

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
tables in ``share/MPAS``. The MPI and PnetCDF libraries are not copied, so the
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

Static Fields
-------------

``make_static`` reads a mesh, ``<name>.grid.nc``, and writes
``<name>.static.nc`` beside it, which has the grid's variables and the static
fields. It runs ``init_atmosphere`` through uwtools' ``mpas_init`` driver. MPAS
and the data are installed first, together, if they are not installed. A
request has these keys:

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
   ``Experiment.step(cycle, "static")``.

``ranks``
   The MPI ranks to run with, by default 1. More ranks need the mesh's
   partition for that many, ``<name>.graph.info.part.<ranks>``, from the mesh
   agent's ``partition_mesh``, and the agent's ``ranks_per_node`` sets how many
   go on each node. The step takes about four minutes even for a small mesh,
   since reading the data dominates it, and more ranks do not make that
   faster.

``namelist``
   Optionally, ``init_atmosphere`` namelist options, as
   ``{group: {option: value}}``, which override the agent's, except the ones
   the paths set: ``config_init_case``, ``config_geog_data_path`` and
   ``config_block_decomp_file_prefix``, which raise ``ValueError``. The options are
   not checked, by the agent or by uwtools, so an option in the wrong group, or
   a misspelled one, fails in ``init_atmosphere``, which reads the namelist
   first, and the error has the end of its log.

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
  ``topo_ugwp`` and writes a second file, ``<name>.ugwp_oro_data.nc``.

The files are written beside the mesh under temporary names, which are renamed
once ``init_atmosphere`` has exited without error and the static file has the
variables the options need. The run is in a new directory beside ``run_dir``,
which takes its place last, so a run that fails leaves ``run_dir``, the mesh
and its earlier files as they were. A run that is killed leaves its temporary
files and directory, whose names start with a dot, which can be removed.
Requests for one mesh wait for each other.

``<name>.static.json`` records the MPAS version, the options, ``geog_dir``, the
MD5 of the grid, the ranks and ``run_dir``, and ``run_dir`` has a copy as
``static.json``. A request is reused if the version, options, ``geog_dir`` and
grid match, whatever the ranks and ``run_dir``. A ``<name>.static.nc``
with no matching record raises ``FileExistsError``, unless ``overwrite`` is
true, so an earlier file of other options, or of someone else, is not replaced
by chance.

The result has the ``static`` file, the ``grid``, the ``ugwp_oro_data`` file if
the options make one, the ``run_dir``, the ``record`` and ``reused``. A
``ranks`` with no partition, an invalid request or a path too long for MPAS,
which keeps paths in 512 characters, raises ``ValueError``.

Deployment Example
------------------

This example builds MPAS in an experiment directory, with both agent resources
running locally. ``chiltepin.experiment.Experiment`` names the experiment's
paths, and makes none of them:

.. code-block:: python

   import asyncio

   from chiltepin import AgentRuntime, Workflow
   from chiltepin.agents.mpas import ModelAgent
   from chiltepin.experiment import Experiment


   async def main():
       experiment = Experiment("my-experiment")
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
               mpas = await model.install_mpas(str(experiment.tools / "mpas"))
               print(mpas["init_atmosphere"], mpas["atmosphere"])


   asyncio.run(main())
