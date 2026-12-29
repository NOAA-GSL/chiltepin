UPP Agent
=========

``chiltepin.agents.upp.UPPAgent`` builds the `Unified Post Processor
<https://github.com/NOAA-EMC/UPP>`_ (UPP) and runs it on the files the
:doc:`mpassit` made from an MPAS forecast. UPP reads each file, on its regular
grid, and writes the fields of its control file to GRIB2 files: on pressure
levels, on the model's levels, and at the surface and in the column. It runs
through the UPP driver of `uwtools <https://uwtools.readthedocs.io>`_. UPP posts
other models' output too, such as WRF's and FV3's, but the agent posts only
MPASSIT's files of MPAS forecasts, for now.

For the API reference, see :doc:`../api/agents/upp`.

Requirements
------------

* Chiltepin installed in the agent and task execution environments, with no
  extra. The tasks need uwtools.
* Authentication via ``chiltepin login`` before launching the agent.
* Network access to the Academy Exchange from the agent, and from the
  ``service`` resource to GitHub, for UPP's source, which it downloads with
  ``wget`` and unpacks with ``tar``, recording its ``sha256sum``.
* On the ``compute`` resource: CMake, ``make``, a Fortran and a C compiler,
  MPI, NetCDF, and the libraries UPP's own ``modulefiles/upp_common.lua``
  lists: ``jasper``, ``libpng``, ``zlib``, ``hdf5``, ``netcdf-c``, ``bacio``,
  ``crtm``, ``g2``, ``g2tmpl``, ``ip``, ``w3emc``, ``nemsio``, ``sigio`` and
  ``wrf-io``, which CMake finds in the resource's environment. With
  spack-stack, load their modules. And ``perl`` with ``XML::LibXML``, which
  UPP's preprocessor of control files needs.
* On the ``mpi`` resource: the same modules, and uwtools. If ``wgrib2`` is on
  the resource's ``PATH``, the agent writes the statistics of each message of
  the files beside them.
* MPASSIT's run, the forecast's record, and the directories UPP is built and
  run in, at the same paths on the agent and the ``mpi`` resource.

The tests' platform configurations load these modules in their
``upp_environment``, which the test adds to the UPP agent's ``compute`` and
``mpi`` resources.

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
   Downloads UPP's source. It needs internet access to GitHub.
``compute``
   Builds UPP and makes its control files.
``mpi``
   Runs UPP, one task for each time MPASSIT interpolated. Its tasks import
   chiltepin and uwtools.

Actions
-------

``install_upp(upp_dir)``
   Downloads UPP on the ``service`` resource, builds it on the ``compute``
   resource, in ``upp_dir/<commit>``, and makes its control files there, as
   `Building UPP`_ describes, unless it is built there already, and returns
   the path of the ``upp.x`` executable. The build's logs are in
   ``upp_dir/logs``: ``upp_download.stdout`` and ``.stderr``, and
   ``upp_build.stdout`` and ``.stderr``. A failed download or build raises
   ``RuntimeError``, naming the log, and keeps the source in
   ``upp_dir/src-<commit>`` to debug. ``run_upp`` calls it when it needs UPP,
   so it need not be called first.
``run_upp(request, overwrite=False)``
   Runs UPP on MPASSIT's files, on the ``mpi`` resource, as described in
   `Running UPP`_, and returns the run's record, as `The record`_ describes.
   The result also has ``run_dir``, ``record``, the path of ``upp.json``, and
   ``reused``, whether an earlier run was returned in place of a new one.

   An invalid request, MPASSIT's files that are not there, were made from
   another run of the forecast, or have two times of one forecast hour, or a
   forecast with a microphysics other than
   WSM6 or Thompson raises ``ValueError`` before UPP is built or anything runs.
   A ``run_dir`` that holds something other than a run of UPP raises
   ``FileExistsError``. A missing resource, a failed build, or a time that UPP
   fails at raises ``RuntimeError``, with the end of UPP's log.

Building UPP
------------

The agent builds a pinned commit of UPP, ``christopherwharrop-noaa/UPP`` at
``c2dfdbf``: NOAA-EMC's ``develop`` at ``394e2f9``, with one fix. UPP's MPAS
reader copied the staggered ``U`` wind to one point past the end of the array
it copies to, which on more than one rank corrupted memory, and UPP aborted
with ``double free or corruption`` as it ended. The fix changes no output. The
pin moves back to NOAA-EMC once it has the fix. UPP's reader of MPASSIT's files
takes ``PHB`` as a height, in m, which the :doc:`mpassit`'s pin writes, so the
two pins move together.

UPP is built with its CMake build, with the WRF I/O library it reads MPASSIT's
files with, and installed in ``upp_dir/<commit>``, where ``<commit>`` is the
commit's first 7 characters. Its ``parm`` directory and the lookup tables of
its ``fix`` directory are copied to ``upp_dir/<commit>/share``. The control
files are made then, in ``upp_dir/<commit>/share/control``, as `Fields`_
describes. UPP's table of the fields it can write lacks the mark that ``LAI``
is an NCEP field, and UPP aborts when it looks it up, so the copy of the
table the control files are made with has it. ``upp_dir/<commit>/.installed``,
written last, records the repository, the commit, the SHA-256 of the source it
was built from, the MD5 of each control file, and a digest of the fields each
leaves out. An install without it, without its control files, or with control
files that leave out other fields than the agent's lists, as an earlier
version of the agent made, is built again.

Each experiment can build its own UPP, in its tools directory, such as
``<experiment>/tools/upp``. The build takes about two minutes. Builds of one
``upp_dir`` by one agent wait for each other, but two agents must not build in
one ``upp_dir`` at once.

Running UPP
-----------

The request has:

``mpassit``
   The ``run_dir`` of the :doc:`mpassit`'s run. Its ``mpassit.json`` names
   MPASSIT's files and the forecast, whose ``forecast.json`` gives the
   forecast's start and its physics. A forecast that ran again since MPASSIT
   read it is refused.
``upp_dir``
   The directory UPP is built in, as for ``install_upp``.
``run_dir``
   The directory to run UPP in, such as ``<experiment>/<cycle>/upp``.
``ranks``
   The MPI ranks to run each time with, by default 1. UPP divides the grid
   among them itself, so no partition is needed.

UPP runs on each of MPASSIT's files at once, each in a directory of its own,
named for its time, with the control file of the forecast's microphysics, and
writes ``POSTPRS``, ``POSTNAT`` and ``POSTTWO``, named for the forecast hour,
such as ``POSTTWO.GrbF06``. UPP is built with OpenMP, and runs with one thread
a rank, so a run takes the cores its ranks were given. The runs take place in
a new directory beside ``run_dir``, which takes its place once every time is
done, so a run that fails leaves ``run_dir`` as it was. The files of every
time are then side by side in ``run_dir``, so MPASSIT's run must have no two
times of one forecast hour. A run of the same MPASSIT files, microphysics,
control file and UPP is reused, unless ``overwrite`` is true.

Fields
~~~~~~

UPP's control file for MPAS is RRFS's, ``parm/mpas/rrfs_mpas_postcntrl.xml``,
202 fields. UPP reads an input its file lacks as zero, with no sign that it is
missing, and computes what needs it from the zeros. And for MPAS it assumes
the Thompson microphysics, whatever the forecast ran. So the agent makes a
control file for each microphysics from RRFS's, without the fields that would
come out wrong:

For both, the fields that need what the MPAS release, or either physics suite,
does not have: GSL MPAS's precipitation, snow and graupel buckets, and its
hourly maximum and minimum diagnostics, such as of reflectivity, updraft
helicity, wind and hail, smoke, fire and aerosols, the column liquid and ice
water, the number concentrations of cloud droplets, graupel and aerosols, the
GSD precipitation type, and two lightning threats UPP cannot write. The
``thompson`` file has 152 fields.

For a forecast with the WSM6 microphysics, as the ``mesoscale_reference``
suite has, also the fields of the Thompson scheme's rain and ice numbers and
of the MYNN boundary layer, which that suite does not run: TKE, the mixing
length, and every field of the cloud cover, since UPP reads MPAS's cloud
fraction only from MYNN's. That is the total, low, middle, high and boundary
layer cloud cover, the ceiling, and the cloud base and top. The ``wsm6`` file
has 136 fields.

``chiltepin.agents.upp._mpas`` lists each field left out, with why. They were
found by running UPP on each field of the control file with the inputs MPAS
does not supply set to marker values, and finding which fields the markers
changed. That was done on one time of one forecast of each suite, of the
tests' 50 km mesh over Colorado, made dry, rainy, snowy and over the ocean. In
those cases, with both control files, UPP's files were the same on repeated
runs, and no field changed with the markers. A field whose code those cases
do not reach could still use an input MPAS lacks. On the 55 levels of that
forecast, the ``thompson`` file writes 1683 messages a time, and the ``wsm6``
file 1397.

UPP reads some inputs by the names of WRF's variables. The :doc:`mpas_model`'s
forecast writes the MPAS variables of those names, as its profile of variables
maps them, and some by MPAS's own name, which choices of the agent's are, not
RRFS's: the sea ice is MPAS's ``xice``, its fraction, not ``seaice``, its flag,
and the ground heat flux is ``grdflx``, of the same sign as WRF's, as both come
from the Noah land surface. With WSM6, the cloud cover could perhaps be made
from MPAS's own cloud fraction, ``cldfrac``, which both suites write. None of
these has been checked by someone who knows UPP's physics.

The markers show which fields use an input MPAS lacks, not where UPP applies
the Thompson scheme's assumptions to WSM6's values. By UPP's code, the fields
the ``wsm6`` file keeps use no number concentrations, no tables of a
microphysics scheme, and none of its icing or satellite calculations. Its
reflectivity is MPAS's own, which MPAS computes for WSM6 as well.

The record
~~~~~~~~~~

``run_dir/upp.json`` records what the run read and made:

``upp``
   The UPP built: its ``repository`` and ``commit``.
``mpassit`` and ``mpassit_md5``
   MPASSIT's ``run_dir``, and the MD5 of its ``mpassit.json``.
``suite``, ``left_out`` and ``control_md5``
   The control file, ``thompson`` or ``wsm6``, an MD5 of the fields it leaves
   out, and the MD5 of the control file.
``outputs``
   For each time, its ``time``, as ``YYYY-MM-DDTHH:MM:SSZ``, its ``files``, by
   name, ``POSTPRS``, ``POSTNAT`` and ``POSTTWO``, their ``messages``, and the
   inputs UPP did not find, ``not_found``, which no field written uses.

Limits
~~~~~~

* Only MPASSIT's files of MPAS forecasts with the WSM6 or the Thompson
  microphysics are posted.
* UPP runs with one OpenMP thread a rank. More would need the size of the
  ``mpi`` resource's nodes, to place the ranks.
* The satellite brightness temperatures are off, as in RRFS's control file.

Deployment Example
------------------

This example posts MPASSIT's files of a forecast in an experiment directory, on
2 ranks, with UPP built in the experiment. The :doc:`mpas_experiment` runs it
as its last step, given a UPP agent:

.. code-block:: python

   import asyncio
   from pathlib import Path

   from chiltepin import AgentRuntime, Workflow
   from chiltepin.agents.upp import UPPAgent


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
               upp = await manager.launch(
                   UPPAgent,
                   executor="agent-executor",
                   agent_workflow_config={
                       "service": local,
                       "compute": local,
                       "mpi": mpi,
                   },
                   agent_workflow_run_dir="upp-agent-runinfo",
               )
               run = await upp.run_upp(
                   {
                       "mpassit": str(cycle / "mpassit"),
                       "upp_dir": str(experiment / "tools" / "upp"),
                       "run_dir": str(cycle / "upp"),
                       "ranks": 2,
                   }
               )
               for output in run["outputs"]:
                   print(output["time"], output["files"], output["messages"])


   asyncio.run(main())
