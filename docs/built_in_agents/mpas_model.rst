MPAS Model Agent
================

``chiltepin.agents.mpas.ModelAgent`` builds MPAS-Atmosphere and runs it. MPAS
builds two programs, called cores. ``init_atmosphere`` makes a mesh's static
fields and a run's initial and lateral boundary conditions, and ``atmosphere``
is the forecast model. This agent builds both, with MPAS's CMake build.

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

Launch Arguments
----------------

``mpas_version``
   The MPAS release to build, by default ``"8.4.2"``, the latest when this
   agent was written. Releases before 8.0 are refused. Other 8.x releases may
   build differently, and only 8.4.2 has been tested. The source of 8.4.2 is
   checked against the SHA-256 in the release's notes.

``build_jobs``
   How many compiles the build runs at once, from 1 to 64, by default 4.

Agent Configuration
-------------------

The agent workflow configuration must contain these resources:

``service``
   Downloads MPAS. It needs internet access to GitHub, ``git`` and ``python3``.

``compute``
   Builds MPAS. It needs no internet access.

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
