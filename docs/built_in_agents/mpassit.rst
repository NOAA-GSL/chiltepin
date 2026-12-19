MPASSIT Agent
=============

``chiltepin.agents.mpas.MPASSITAgent`` builds `MPASSIT
<https://github.com/NOAA-GSL/MPASSIT>`_, the MPAS Structured Interpolation
Tool, and runs it on a forecast the :doc:`mpas_model` ran. MPASSIT reads a
history file and a diagnostics file of one time of the forecast, on the
mesh's cells, and writes them on a regular grid, in the form of a WRF output
file, which UPP reads. It runs through the MPASSIT driver of `uwtools
<https://uwtools.readthedocs.io>`_.

For the API reference, see :doc:`../api/agents/mpassit`.

Requirements
------------

* Chiltepin installed in the agent and task execution environments. The agent
  needs the ``mpas`` extra for ``run_mpassit``, which reads the mesh, the
  forecast's variables and MPASSIT's files with numpy and netCDF4. The tasks
  need uwtools, and no extra.
* Authentication via ``chiltepin login`` before launching the agent.
* Network access to the Academy Exchange from the agent, and from the
  ``service`` resource to GitHub, for MPASSIT's source, which it downloads
  with ``wget`` and unpacks with ``tar``, recording its ``sha256sum``.
* On the ``compute`` resource: CMake, ``make``, a Fortran and a C compiler,
  MPI, NetCDF for C and Fortran, and **ESMF 8.3 or newer**, all of which
  CMake finds in the resource's environment. With spack-stack, load the
  ``esmf`` module after ``netcdf-fortran`` and ``parallel-netcdf``, and put
  ``PYTHONPATH`` back, as `ESMF's module`_ describes.
* On the ``mpi`` resource: the same modules, and uwtools. MPASSIT links ESMF
  statically, but its dependencies, such as ``libpioc.so``, come with the
  ``esmf`` module.
* The forecast, the mesh's partitions, and the directories MPASSIT is built
  and run in, at the same paths on the agent and the ``mpi`` resource.

ESMF's module
~~~~~~~~~~~~~

spack-stack's ``esmf`` module also loads its own Python and numpy, and puts
that Python first on ``PATH`` and its packages on ``PYTHONPATH``. A Python of
another version, such as the workflow's, then cannot import numpy at all, so
any task that needs numpy or netCDF4 on a resource that loads the module
fails. The agent's own tasks import neither. To keep other tasks working,
put ``PYTHONPATH`` back after the module is loaded, in the resource's
``environment``:

.. code-block:: yaml

   environment:
     - "module load netcdf-fortran"
     - "module load parallel-netcdf"
     - "_pythonpath=$PYTHONPATH"
     - "module load esmf"
     - "export PYTHONPATH=$_pythonpath"

``python3`` on ``PATH`` is still the module's Python. The workflow's workers
keep the Python they were installed with, so this affects only scripts that
run ``python3`` by name.

Launch Arguments
----------------

``build_jobs``
   How many compiles the build runs at once, from 1 to 64, by default 4.

``ranks_per_node``
   How many MPI ranks of a run go on each node of the ``mpi`` resource, by
   default all of them on one node.

Agent Configuration
-------------------

The agent workflow configuration must contain these resources:

``service``
   Downloads MPASSIT's source. It needs internet access to GitHub.

``compute``
   Builds MPASSIT.

``mpi``
   Runs MPASSIT, one task for each time of the forecast. Its tasks import
   chiltepin and uwtools.

Actions
-------

``install_mpassit(mpassit_dir)``
   Downloads MPASSIT on the ``service`` resource and builds it on the
   ``compute`` resource, in ``mpassit_dir/<commit>``, unless it is built there
   already, and returns the path of the ``mpassit`` executable. The build's
   logs are in ``mpassit_dir/logs``: ``mpassit_download.stdout`` and
   ``.stderr``, and ``mpassit_build.stdout`` and ``.stderr``. A failed
   download or build raises ``RuntimeError``, naming the log, and keeps the
   source in ``mpassit_dir/src-<commit>`` to debug. ``run_mpassit`` calls it
   when it needs MPASSIT, so it need not be called first.

``run_mpassit(request, overwrite=False)``
   Runs MPASSIT on a forecast, on the ``mpi`` resource, as described in
   `Running MPASSIT`_, and returns the run's record, as `The record`_
   describes. The result also has ``run_dir``, ``record``, the path of
   ``mpassit.json``, and ``reused``, whether an earlier run was returned in
   place of a new one.

   An invalid request, a forecast that is not there, or more than one rank
   with no partition of the mesh for that many raises ``ValueError`` before
   MPASSIT is built or anything runs. A ``run_dir`` that holds something other
   than a run of MPASSIT raises ``FileExistsError``. A missing resource, a
   failed build, or a time that MPASSIT fails at raises ``RuntimeError``, with
   the end of MPASSIT's log.

Building MPASSIT
----------------

The agent builds a pinned commit of MPASSIT,
``christopherwharrop-noaa/MPASSIT`` at ``480add9``: NOAA-GSL's ``gsl/develop``
at ``58fc18d``, with two fixes. That ``gsl/develop`` leaves some points of the
staggered ``V`` wind missing, -9999 through every level, since its regrid of
``V`` does not pass ESMF the list of unmapped points it fills, as the regrid
of ``U`` does. And it never reads the units of the ``nVertLevelsP1`` fields,
``zgrid`` and ``w``, so each rank writes ``W``'s units from memory that was not
set. With more than one rank, the ranks' files then differ, and MPASSIT hangs
when it ends their definition, as it did on 2 ranks on a
``convection_permitting`` forecast's files. The pin moves back to NOAA-GSL once
it has the fixes.

MPASSIT is built with its CMake build, which finds the compilers, MPI, NetCDF
and ESMF, and installed in ``mpassit_dir/<commit>``, where ``<commit>`` is the
commit's first 7 characters. Its variable lists, ``parm``, are copied to
``mpassit_dir/<commit>/share/parm``. ``mpassit_dir/<commit>/.installed``,
written last, records the repository, the commit and the SHA-256 of the
source it was built from. An install without it is built again.

Each experiment can build its own MPASSIT, in its tools directory, such as
``<experiment>/tools/mpassit``, so the experiment keeps the MPASSIT it was run
with. The build takes about a minute. Builds of one ``mpassit_dir`` by one
agent wait for each other, but two agents must not build in one
``mpassit_dir`` at once.

Running MPASSIT
---------------

A request is a dictionary:

.. code-block:: python

   {
       "forecast": "/path/to/experiment/2024060112/forecast",
       "mpassit_dir": "/path/to/experiment/tools/mpassit",
       "run_dir": "/path/to/experiment/2024060112/mpassit",
       "ranks": 4,  # optional, by default 1
       "target_grid": {...},  # optional
   }

``forecast`` is the ``run_dir`` of the forecast, whose ``forecast.json`` lists
its history and diagnostics files, and its initial conditions, whose mesh
MPASSIT reads. ``ranks`` more than one needs the mesh's partition for that
many ranks, which the :doc:`mpas_mesh` makes. Any other key raises
``ValueError``.

MPASSIT runs once for each time the forecast wrote both a history and a
diagnostics file, which, with the forecast's default intervals, is every
history time. The times run at once, each as a task of its own, in its own
directory, ``<YYYY-MM-DD_HH.MM.SS>``, and each writes
``mpassit.<YYYY-MM-DD_HH.MM.SS>.nc`` in ``run_dir``. MPASSIT writes in WRF's
form (``wrf_mod_vars``), with the winds on the staggered grid, ``T`` as the
potential temperature less 300 K, and WRF's base and perturbation fields,
such as ``PB``, ``P``, ``MU`` and ``PH``, as UPP reads them.

The run is in a new directory beside ``run_dir``, ``.<name>.new-<id>``, which
takes ``run_dir``'s place once every time is done. A run that fails is
removed, and leaves ``run_dir`` as it was. A run of the same forecast, by the
MD5 of its ``forecast.json``, with the same target grid and MPASSIT, whose
files are all there, is reused, unless ``overwrite`` is true.

Variable lists
~~~~~~~~~~~~~~

MPASSIT reads the fields its lists name: ``histlist_2d``, ``histlist_3d`` and
``histlist_soil`` from the history file, and ``diaglist`` from the
diagnostics file. Its lists are RRFS's, which name variables that other
physics and outputs do not write, such as the Thompson microphysics' ``ni``
and ``nr``, or that a forecast writes in the other file, and MPASSIT stops on a
variable its file does not have. So each variable of a list goes in the list
of the file that has it, the history file first, by its dimensions there, or
is left out. A variable with levels is read only from a history file, since
MPASSIT reads those of the diagnostics file as one level. UPP, which reads
MPASSIT's files, reads more fields than MPASSIT's lists name, and fills those
it does not find with a missing value. So the agent adds to the lists, in the
same way, the variables of the profile in ``chiltepin.agents.mpas._variables``,
which maps the WRF names UPP reads to MPAS variables, unless a list has them
already, by their MPAS name or, of the variables the files have, their WRF
name: the surface roughness
and friction velocity, the soil and vegetation types, the precipitation of each
time step, the 3D radar reflectivity, the downward shortwave radiation, and
the boundary layer fields of the MYNN scheme, among others. The :doc:`mpas_model`
writes them in its history files when its MPAS has them. Each
run gets the lists without the variables the forecast's files do not have, such
as those of a physics scheme that is not in use, and the record lists them in
``dropped``, under ``extra`` for those of the table. The first time's files
are read for the variables, which are those of every time of one run of the
forecast.

Target grid
~~~~~~~~~~~

By default, the target grid is derived from the mesh:

* A regional mesh's is a Lambert conformal grid, tangent at the latitude of
  the center of the mesh's interior cells, at the mesh's finest spacing. Its
  rectangle is about that center, and as large as the interior cells cover:
  the agent trims the edge with the most points the cells do not cover until
  none is left. It leaves out the boundary cells, which the lateral boundary
  conditions drive, and has no missing values. The grid is placed on the
  6370 km sphere MPASSIT uses, not MPAS's. A mesh centered within 5 degrees
  of the equator is refused, since a Lambert conformal map cannot be tangent
  there, and needs a ``target_grid``.
* A global mesh's is a global latitude-longitude grid, at the spacing nearest
  the mesh's median spacing of 0.125, 0.25, 0.5, 1, 1.5, 2, 2.5, 3, 4 and 5
  degrees. On a global grid, MPASSIT leaves the last column of the staggered
  ``U``, at 360 degrees, missing.

A request's ``target_grid`` gives a grid of its own, with the options of
MPASSIT's namelist:

.. code-block:: python

   {
       "type": "lambert",  # or "mercator", "polar", "lat-lon"
       "nx": 1800,  # staggered points, one more than the cells
       "ny": 1060,
       "dx": 3000.0,
       "dy": 3000.0,
       "ref_lat": 38.5,
       "ref_lon": -97.5,
       "truelat1": 38.5,
       "truelat2": 38.5,
       "stand_lon": -97.5,
   }

``type``, ``nx`` and ``ny`` are needed. The others are finite numbers, besides
``is_regional``, which is ``True`` or ``False``: ``dx`` and ``dy``, which are
positive, in meters, or degrees on a latitude-longitude grid, ``ref_lat`` and
``ref_lon``, the reference point, at the grid's center unless ``ref_x`` and
``ref_y``, which come together, say which cell it is, counted from 1,
``truelat1``, ``truelat2``, ``stand_lon``, ``pole_lat`` and ``pole_lon``. The
agent checks, before it builds anything, what MPASSIT needs of each type:
``dx``, ``dy``, ``ref_lat``, ``ref_lon`` and ``truelat1`` of a Lambert,
Mercator or polar grid, and ``stand_lon`` of a Lambert or polar one; of a
regional latitude-longitude grid, ``dx``, ``dy``, ``ref_lat`` and ``ref_lon``;
and of a global one, with ``is_regional`` ``False``, a ``stand_lon`` and no
``dx`` or ``dy``, which MPASSIT takes from ``nx`` and ``ny``. Where a grid is
outside the mesh, MPASSIT writes -9999, and the record counts them.

The record
~~~~~~~~~~

``run_dir/mpassit.json`` records what the run read and made:

``mpassit``
   The MPASSIT built: its ``repository`` and ``commit``.

``forecast`` and ``forecast_md5``
   The forecast's ``run_dir``, and the MD5 of its ``forecast.json``.

``target_grid``
   The target grid.

``dropped``
   The variables of each list the forecast's files lack, for the lists that
   have any, and under ``extra``, those of the profile.

``outputs``
   MPASSIT's files, each with its ``path``, its ``time``, as
   ``YYYY-MM-DDTHH:MM:SSZ``, and ``missing``, the values of each variable that
   MPASSIT left missing, for the variables that have any.

Deployment Example
------------------

This example interpolates a forecast the :doc:`mpas_model` ran in an
experiment directory, on 4 ranks, with MPASSIT built in the experiment. The
:doc:`mpas_experiment` runs it as its last step:

.. code-block:: python

   import asyncio
   from pathlib import Path

   from chiltepin import AgentRuntime, Workflow
   from chiltepin.agents.mpas import MPASSITAgent


   async def main():
       experiment = Path("my-experiment").absolute()
       cycle = experiment / "2024060112"
       controller_config = {"agent-executor": {"provider": "localhost"}}
       local = {"provider": "localhost"}
       mpi = {
           "provider": "localhost",
           "mpi": True,
           "mpi_launcher": "mpiexec",
           "max_mpi_apps": 2,
       }
       workflow = Workflow(controller_config, run_dir="controller-runinfo")
       with workflow:
           runtime = AgentRuntime(workflow)
           async with await runtime.manager() as manager:
               mpassit = await manager.launch(
                   MPASSITAgent,
                   executor="agent-executor",
                   agent_workflow_config={
                       "service": local,
                       "compute": local,
                       "mpi": mpi,
                   },
                   agent_workflow_run_dir="mpassit-agent-runinfo",
               )
               run = await mpassit.run_mpassit(
                   {
                       "forecast": str(cycle / "forecast"),
                       "mpassit_dir": str(experiment / "tools" / "mpassit"),
                       "run_dir": str(cycle / "mpassit"),
                       "ranks": 4,
                   }
               )
               for output in run["outputs"]:
                   print(output["path"], output["time"], output["missing"])


   asyncio.run(main())
