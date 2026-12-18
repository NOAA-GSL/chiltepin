WPS Agent
=========

``chiltepin.agents.wps.WPSAgent`` builds ``ungrib``, the program of the WRF
Preprocessing System (WPS) that reads a source model's GRIB files and writes
them as WPS intermediate files, which MPAS's ``init_atmosphere`` reads. It
builds WPS without WRF, since ``ungrib`` does not need it, and runs ``ungrib``
on the files the :doc:`input_data` staged for a run, through the ungrib driver
of `uwtools <https://uwtools.readthedocs.io>`_.

For the API reference, see :doc:`../api/agents/wps`.

Requirements
------------

* Chiltepin installed in the agent and task execution environments. The agent
  needs no extra.
* Authentication via ``chiltepin login`` before launching the agent.
* Network access to the Academy Exchange from the agent, and from the
  ``service`` resource to GitHub, for WPS's source, which it downloads with
  ``wget`` and unpacks with ``tar``, recording its ``sha256sum``.
* On the ``compute`` resource: CMake 3.20 or newer, ``make``, and C, C++ and
  Fortran compilers, with a Fortran compiler listed in `Compilers`_. WPS
  compiles no C++, but its CMake build needs a C++ compiler. WPS brings its
  own zlib, libpng and JasPer, so no GRIB libraries are needed.
* The input data's files, and the directories WPS is built and ``ungrib`` run
  in, at the same paths on the agent and the ``compute`` resource.

Launch Arguments
----------------

``wps_version``
   The WPS release to build, by default ``"4.7.0"``, the latest when this
   agent was written. Other releases may build differently, and only 4.7.0
   has been tested.

``build_jobs``
   How many compiles the build runs at once, from 1 to 64, by default 1. With
   more, WPS 4.7.0's CMake build can fail now and then with ``Cannot rename
   module file``, when two compiles of ``ungrib`` write the same Fortran
   module file at once. The build is small, so one compile at a time costs
   little.

Agent Configuration
-------------------

The agent workflow configuration must contain these resources:

``service``
   Downloads WPS's source. It needs internet access to GitHub.

``compute``
   Builds WPS, and runs ``ungrib``. Its tasks import chiltepin and uwtools.

For local execution:

.. code-block:: python

   agent_config = {
       "service": {"provider": "localhost"},
       "compute": {"provider": "localhost"},
   }

Actions
-------

``install_wps(wps_dir)``
   Downloads WPS on the ``service`` resource and builds it on the ``compute``
   resource, in ``wps_dir/<version>``, unless it is built there already, and
   returns the path of the ``ungrib`` executable. The build's logs are in
   ``wps_dir/logs``: ``wps_download.stdout`` and ``.stderr``, and
   ``wps_build.stdout`` and ``.stderr``. A failed download or build raises
   ``RuntimeError``, naming the log, and keeps the source in
   ``wps_dir/src-<version>`` to debug. ``run_ungrib`` calls it when it needs
   WPS, so it need not be called first.

``run_ungrib(request, overwrite=False)``
   Runs ``ungrib`` on a run's input data, on the ``compute`` resource, as
   described in `Running ungrib`_, and returns the run's record, as
   `The record`_ describes. The result also has ``run_dir``, ``record``, the
   path of ``ungrib.json``, and ``reused``, whether an earlier run was
   returned in place of a new one.

   An invalid request, input data that is not all staged or not evenly spaced
   in whole hours, a source with no Vtable when the request gives none, or a
   GRIB file or the request's Vtable that is not there, raises ``ValueError``
   before WPS is built or anything runs. A ``run_dir`` that holds something
   other than a run of ``ungrib`` raises ``FileExistsError``. A WPS build that
   lacks the source's Vtable raises ``ValueError``. A missing resource, a
   failed build, or a run of ``ungrib`` that fails raises ``RuntimeError``,
   the last with the end of ``ungrib``'s log.

Building WPS
------------

WPS is built with its CMake build, without WRF (``-DUSE_WRF=OFF``), with the
zlib, libpng and JasPer it bundles (``-DBUILD_EXTERNALS=ON``). Its CMake build
takes only JasPer 1.900, so a newer JasPer on the system is not used.

Compilers
~~~~~~~~~

CMake finds the compilers, as it does for any project: from ``FC`` and ``CC``
(and ``CXX``) in the ``compute`` resource's environment, or by searching
``PATH``. To build with Intel's compilers, for example, load their module in
the resource's ``environment``, or set:

.. code-block:: yaml

   compute:
     environment:
       - "export FC=ifx CC=icx CXX=icpx"

WPS needs flags CMake cannot work out: its intermediate files are big-endian,
and its preprocessor needs definitions for each compiler. WPS's
``configure_new`` takes these from a stanza of its ``arch/configure.defaults``,
which it chooses by its description, or by asking, so it cannot run unattended
without naming the compiler. The agent runs ``cmake`` itself instead, with a
file of settings for each Fortran compiler, copied from WPS 4.7.0's stanza for
it. CMake reads them, through ``CMAKE_PROJECT_INCLUDE``, once it has found the
compiler:

.. list-table::
   :header-rows: 1

   * - Compiler ID
     - Compiler
     - Fortran flags
     - C flags
   * - ``GNU``
     - ``gfortran``
     - ``-O -fconvert=big-endian -frecord-marker=4``
     -
   * - ``IntelLLVM``
     - ``ifx``
     - ``-convert big_endian``
     - ``-w``
   * - ``Intel``
     - ``ifort``
     - ``-convert big_endian``
     - ``-w``
   * - ``NVHPC``, ``PGI``
     - ``nvfortran``, ``pgf90``
     - ``-byteswapio -O``
     - ``-O``
   * - ``Cray``
     - ``ftn``
     - ``-N255 -h byteswapio``
     - ``-O2``

Only ``GNU`` has been tested. Another Fortran compiler stops the build, with
a message naming it and the supported ones. The settings are in
``chiltepin/agents/wps/cmake``, and a new WPS release may need them updated
from its stanzas.

The same file also gives WPS 4.7.0's ``g2`` library the bundled JasPer's and
libpng's headers, which it includes but, since it does not link them, does not
find by itself.

The install
~~~~~~~~~~~

WPS's Vtables are copied to ``wps_dir/<version>/share/Variable_Tables``, and
the settings to ``wps_dir/<version>/share/chiltepin-cmake``.
``wps_dir/<version>/.installed``, written last, records the version, the
SHA-256 of the source it was built from, and the Fortran and C compilers
CMake found, each with its ID, version and path:

.. code-block:: text

   WPS 4.7.0
   sha256 <checksum>
   fortran GNU 13.4.0 /usr/bin/gfortran
   c GNU 13.4.0 /usr/bin/cc

An install without ``.installed`` is built again. One that is there is
reused, whichever compilers are found now, so to build with others, remove
``wps_dir/<version>`` or use another ``wps_dir``.

Each experiment can build its own WPS, in its tools directory, as in
`Deployment Example`_, so the experiment keeps the WPS it was run with. The
build takes a few minutes. Builds of one ``wps_dir`` by one agent wait for each
other, but two agents must not build in one ``wps_dir`` at once.

Running ungrib
--------------

A request is a dictionary:

.. code-block:: python

   {
       "input_data": "/path/to/experiment/2024060112/input_data.json",
       "run_dir": "/path/to/experiment/2024060112/ungrib",
       "wps_dir": "/path/to/experiment/tools/wps",
       "vtable": "/path/to/Vtable.mine",  # optional
   }

``input_data`` is the run's manifest, as ``fetch_input_data`` writes it, and
``run_dir`` the directory ``ungrib`` runs in. Any other key raises
``ValueError``.

``ungrib`` runs once for the run's ICs and LBCs together: it reads every file
the manifest lists, from the first valid time to the last, every interval,
and writes one intermediate file for each time, ``FILE:YYYY-MM-DD_HH``, in
``run_dir``. The files must all be staged, one for each valid time, and the
same whole number of hours apart.

``ungrib`` runs in a new directory beside ``run_dir``, ``.<name>.new-<id>``,
which takes ``run_dir``'s place once it has succeeded: ``ungrib`` exited 0 and
wrote every intermediate file, none of them empty. ``ungrib`` exits 0 even
when its Vtable matches none of the GRIB files' fields, but then writes empty
files. A run that fails is removed, and leaves ``run_dir`` as it was.

A run that read the same files, by the paths, sizes and MD5s the manifest
lists, with the same Vtable, by its name, path and MD5, and the same WPS
version, whose intermediate files are all there, is reused, unless
``overwrite`` is true. A file replaced at the same path and size, where its
store gave no MD5, is not told apart.

Vtables
~~~~~~~

The Vtable tells ``ungrib`` which GRIB fields to read and what to name them.
By default it is WPS's own for the input data's source and grid:

.. list-table::
   :header-rows: 1

   * - Source
     - Grid or product
     - Vtable
   * - GFS
     - ``0p25``, ``0p50``, ``1p00``
     - ``Vtable.GFS``
   * - HRRR
     - ``wrfprs``
     - ``Vtable.RAP.pressure.ncep``
   * - HRRR
     - ``wrfnat``
     - ``Vtable.raphrrr``
   * - RAP
     - ``wrfnat``
     - ``Vtable.raphrrr``
   * - RAP
     - ``awp130pgrb``, ``awip32``
     - ``Vtable.RAP.pressure.ncep``

These Vtables read what each product holds. Which fields a model needs
depends on the model, and the agent does not check for them. For MPAS's
initial conditions, which need soil fields:

* GFS and RAP ``wrfnat`` files give the soil fields.
* ``Vtable.RAP.pressure.ncep`` has no soil fields, so HRRR ``wrfprs`` and
  RAP's pressure-level products give none.
* HRRR ``wrfnat`` files have no soil temperature.

These products' files can still give lateral boundary conditions.

A request's own Vtable, given as ``vtable``, is read in place of WPS's. It is
copied into the run, so the run keeps the Vtable it read, and the record's
``vtable`` has ``copy``, the copy's path. The copy keeps a name that starts
with ``Vtable.``, such as ``Vtable.mine``. Any other name gets that prefix,
so ``my_table`` is copied as ``Vtable.my_table``, and a bare ``Vtable``, the
name of the link ungrib reads, as ``Vtable.custom``.

The record
~~~~~~~~~~

``run_dir/ungrib.json`` records what the run read and made:

``wps_version``
   The WPS version that ran.

``vtable``
   The Vtable read: its ``name``, ``source`` path and ``md5``, and for a
   request's own Vtable, ``copy``.

``input_data``
   The path of the input data's manifest.

``inputs``
   The GRIB files read, each with its ``path``, ``size`` and ``md5``, from the
   manifest.

``start``, ``stop`` and ``step_hours``
   The first and last valid times, as ``YYYY-MM-DDTHH:MM:SSZ``, and the hours
   between them.

``outputs``
   The intermediate files, each with its ``path`` and ``valid_time``.

Deployment Example
------------------

This example stages the GFS data of a 24-hour limited-area run in an
experiment directory, with the :doc:`input_data`, and runs ``ungrib`` on it,
with WPS built in the experiment. Both agents run their tasks locally:

.. code-block:: python

   import asyncio
   from pathlib import Path

   from chiltepin import AgentRuntime, Workflow
   from chiltepin.agents.data import InputDataAgent
   from chiltepin.agents.wps import WPSAgent


   async def main():
       experiment = Path("my-experiment").absolute()
       cycle = "2024060112"
       controller_config = {"agent-executor": {"provider": "localhost"}}
       local = {"provider": "localhost"}
       workflow = Workflow(controller_config, run_dir="controller-runinfo")
       with workflow:
           runtime = AgentRuntime(workflow)
           async with await runtime.manager() as manager:
               data = await manager.launch(
                   InputDataAgent,
                   executor="agent-executor",
                   agent_workflow_config={"service": local},
                   agent_workflow_run_dir="data-agent-runinfo",
               )
               wps = await manager.launch(
                   WPSAgent,
                   executor="agent-executor",
                   agent_workflow_config={"service": local, "compute": local},
                   agent_workflow_run_dir="wps-agent-runinfo",
               )
               await data.fetch_input_data(
                   {
                       "yyyymmddhh": cycle,
                       "ics_or_lbcs": "both",
                       "forecast_length": 24,
                       "lbc_interval_hours": 6,
                       "grid": "1p00",
                       "output_path": str(experiment),
                   }
               )
               run = await wps.run_ungrib(
                   {
                       "input_data": str(experiment / cycle / "input_data.json"),
                       "run_dir": str(experiment / cycle / "ungrib"),
                       "wps_dir": str(experiment / "tools" / "wps"),
                   }
               )
               for output in run["outputs"]:
                   print(output["path"], output["valid_time"])


   asyncio.run(main())
