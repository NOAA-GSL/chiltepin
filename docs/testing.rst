Testing
=======

The Chiltepin test suite uses pytest and requires an editable installation of the 
package (achieved using the ``pip install -e ".[test]"`` installation step).

.. note::
   The full test suite requires HPC resources (Slurm or PBSPro) and is designed to run on Linux
   HPC systems or within the Docker container. macOS and Windows users should use the Docker
   container (see :doc:`container`) to run the complete test suite.

Prerequisites
-------------

Before running tests, ensure you have:

1. Installed Chiltepin with test dependencies: ``pip install -e ".[test]"``
2. Access to an HPC system with Slurm or PBSPro, or use the Docker container
3. Authenticated with Globus (for Globus Compute and Globus Transfer tests)

Globus Authentication
---------------------

The Globus tests require authentication before running. Use the following 
command to authenticate:

.. code-block:: console

   $ chiltepin login

This will open a web browser, or provide a URL, for you to complete the authentication flow.
Compute, Transfer, and Academy scopes are requested together in one login flow.
Sign in with an identity that has access to the integration-test Globus data collections.
Login does not probe collection permissions.

Platform-Specific Testing
-------------------------

**Test Suite Requirements**
  The full test suite requires Slurm or PBSPro schedulers and Globus Compute endpoint configurations.
  You can run the full test suite by:

  1. Using an existing test config on the corresponding HPC system (Hera, Hercules, Ursa)
  2. Creating a new test config for your Slurm/PBSPro system using existing configs as examples
  3. Using the Docker container which provides a Slurm environment (see :doc:`container`)

  **macOS and Windows users**: Use the Docker container to run the complete test suite, as it
  provides the required Slurm scheduler.

**Endpoint Management Tests** (Linux only)
  Tests in ``test_endpoint.py`` (except platform-check tests) and ``test_globus_compute_*.py``
  require the ``globus-compute-endpoint`` package, which is only available on Linux.
  These tests will automatically skip on macOS and Windows with a clear reason message.

**Platform Check Tests**
  Tests that verify ``NotImplementedError`` is raised on non-Linux platforms. These run on
  Linux and macOS to verify proper error handling.

**What This Means:**

* **Linux developers**: Can run full test suite with access to HPC/Slurm or PBSPro
* **macOS developers**: Use Docker container for complete testing (includes endpoint management and Slurm)
* **Windows developers**: Use Docker container (native Windows not supported)
* **CI/CD**: Runs on Linux to ensure all functionality is tested

Running Tests
-------------

Basic Test Execution
~~~~~~~~~~~~~~~~~~~~

To run the full test suite:

.. code-block:: console

   $ pytest --config=tests/configs/<platform>.yaml

Where ``<platform>`` is one of:

* ``docker`` - For the Docker container environment
* ``hera`` - For NOAA Hera HPC system
* ``hercules`` - For NOAA Hercules HPC system
* ``ursa`` - For NOAA Ursa HPC system

You can also provide a custom configuration file if you have specific settings or want
to test against a different environment.

Verbose Output
~~~~~~~~~~~~~~

For more detailed information during testing:

.. code-block:: console

   $ pytest -s -vvv --config=tests/configs/<platform>.yaml

Running Specific Tests
~~~~~~~~~~~~~~~~~~~~~~

To run a specific test file:

.. code-block:: console

   $ pytest -vvv --config=tests/configs/docker.yaml tests/test_endpoint.py

To run a specific test function:

.. code-block:: console

   $ pytest -vvv --config=tests/configs/docker.yaml tests/test_endpoint.py::TestEndpointIntegration::test_configure_default_config_dir

Coverage Reports
----------------

To run tests and generate a coverage report:

.. code-block:: console

   $ pytest --cov=src/chiltepin --cov-report=term --config=tests/configs/<platform>.yaml

This will display a coverage report showing the percentage of lines of code that were
executed during tests. The line numbers of uncovered code will also be displayed for
each file.

Test Organization
-----------------

The test suite is organized into several files:

* ``test_configure.py`` - Tests for configuration parsing and executor creation
* ``test_cli.py`` - Tests for command-line interface functionality
* ``test_auth.py`` - Offline tests for shared Chiltepin authentication, CI, and service consumers
* ``test_tasks.py`` - Tests for task decorators
* ``test_init.py`` - Tests for the chiltepin package initialization
* ``test_workflow.py`` - Tests for the ``Workflow`` context manager
* ``test_agents.py`` - Tests for the agent decorators, runtime and manager
* ``test_agents_package.py`` - Import and serialization compatibility for the agents package
* ``test_endpoint.py`` - Tests for Globus Compute endpoint management (Linux only, except platform-check tests)
* ``test_data.py`` - Tests for data handling utilities
* ``test_parsl_hello.py`` - Basic Parsl integration tests
* ``test_parsl_mpi.py`` - MPI-enabled Parsl integration tests
* ``test_globus_compute_hello.py`` - Basic Globus Compute integration tests (Linux only)
* ``test_globus_compute_mpi.py`` - MPI-enabled Globus Compute integration tests (Linux only)
* ``test_mpas_*.py`` - Tests for the MPAS mesh, model, MPASSIT and experiment agents, as described below
* ``test_input_data_*.py`` - Tests for the input data agent, as described below
* ``test_wps_*.py`` - Tests for the WPS agent, as described below

MPAS Mesh Agent Tests
---------------------

Most of the MPAS mesh agent's tests run without ``--config``, with its programs
and downloads stood in, and need the ``mpas`` and ``llm`` extras, which the
``test`` extra includes. ``test_mpas_mesh.py`` also launches a local agent,
which needs Globus authentication. ``test_mpas_geo_lookup.py`` downloads
Natural Earth's countries and states, about 45 MB, and
``test_mpas_plot_script.py`` the 480km global mesh from UCAR:

* ``test_mpas_mesh.py`` - Request checks, installs and actions, and a local agent
  launched through the agent runtime
* ``test_mpas_plot_script.py`` - The plotting script
* ``test_mpas_geo_lookup.py`` - Looking up places in Natural Earth and Nominatim
* ``test_mpas_region_shapes.py`` - Fitting regions to the shapes the mesh tools make
* ``test_mpas_mesh_prompt.py`` - Reading a mesh request from a prompt with an LLM
* ``test_mpas_mesh_prompt_actions.py`` - The prompt actions
* ``test_mpas_mesh_prompt_refinements.py`` - The requests of prompts that ask
  for refinements
* ``test_mpas_mesh_quality.py`` - The mesh quality checks, on small meshes
  built in the tests
* ``test_mpas_mesh_quality_action.py`` - The ``check_mesh_quality`` action
* ``test_mpas_global_mesh.py`` - The files and cell counts for making a global
  mesh at any resolution
* ``test_mpas_mesh_global_tools.py`` - Installing JIGSAW, mkgrid and
  sphtri_subdiv, with the build tools stood in
* ``test_mpas_mesh_global_generation.py`` - Making a global mesh at a
  resolution that is not downloaded, with the programs stood in
* ``test_mpas_refinement.py`` - The refinement regions of variable-resolution
  global meshes
* ``test_mpas_mesh_refined.py`` - Making variable-resolution global meshes, and
  cuts of them, with the programs stood in

The others make real meshes through a launched agent, and run only with
``--config``. They download from UCAR, GitHub and Natural Earth, and build
Metis and the MPAS-Tools programs, so the platform's ``compute`` resource needs
the compilers and netCDF described in :doc:`built_in_agents/mpas_mesh`, as the
Docker cluster has:

* ``test_mpas_mesh_metis.py`` - Installing Metis and partitioning meshes
* ``test_mpas_mesh_regional.py`` - ``project_hexes`` meshes
* ``test_mpas_mesh_create_region.py`` - ``create_region`` meshes
* ``test_mpas_mesh_plot.py`` - Plots of meshes
* ``test_mpas_mesh_check_quality.py`` - Quality checks of real meshes
* ``test_mpas_mesh_install_global_tools.py`` - Installing JIGSAW, mkgrid and
  sphtri_subdiv
* ``test_mpas_mesh_generate_global.py`` - Global meshes at resolutions that are
  not downloaded, and refined global meshes
* ``test_mpas_mesh_from_prompt.py`` - Meshes from prompts read by a real LLM

The two global-mesh tests also build JIGSAW, mkgrid and sphtri_subdiv, which
need CMake, C and C++ compilers, MPI and PnetCDF on ``compute``, and
``test_mpas_mesh_generate_global.py`` runs mkgrid on the config's ``mpi``
resource.

``test_mpas_mesh_from_prompt.py`` also runs only when ``CHILTEPIN_TEST_LLM_ENV``
names a file that the ``service`` resource sources before its tasks, holding
what the model needs, such as credentials or a server's address.
``CHILTEPIN_TEST_LLM_MODEL`` names the model, by default Claude Sonnet 5.5 on
Bedrock, and ``CHILTEPIN_TEST_LLM_REASONING`` its reasoning effort, if any. CI
uses a local Ollama model, which needs no credentials, started on the cluster's
frontend with ``.github/scripts/start-ollama.sh``:

.. code-block:: console

   $ .github/scripts/start-ollama.sh ~/ollama gpt-oss:20b <version> <sha256> <python> low
   $ CHILTEPIN_TEST_LLM_ENV=~/ollama/ollama.env \
     CHILTEPIN_TEST_LLM_MODEL=ollama_chat/chiltepin-test \
     CHILTEPIN_TEST_LLM_REASONING=low \
     pytest --config=tests/configs/docker.yaml tests/test_mpas_mesh_from_prompt.py

The Ollama version and its checksum are in ``.github/workflows/test-suite.yaml``.

Input Data Agent Tests
----------------------

The input data agent's tests run without ``--config``, with the stores stood
in, except the last three:

* ``test_input_data_catalog.py`` - The catalog of sources, grids and stores
* ``test_input_data_request.py`` - Checking requests, and the files each one
  needs
* ``test_input_data_http.py`` - Asking stores for files with HEAD requests
* ``test_input_data_stage.py`` - Staging files, against an HTTP server the
  test runs on this machine, which can cut transfers off and send wrong bytes
* ``test_input_data_agent.py`` - The agent's actions
* ``test_input_data_answer.py`` - Working out a request from a model's
  reading of a prompt: days, hours, time zones and defaults
* ``test_input_data_prompt.py`` - Reading a prompt with an LLM, with its
  answers stood in
* ``test_input_data_resolve.py`` - Real requests, resolved by a launched agent,
  which runs only with ``--config``. Its ``service`` resource sends HEAD
  requests for GFS, HRRR and RAP files to NOAA's data on Amazon Web Services
  and to NOMADS, and downloads nothing.
* ``test_input_data_fetch.py`` - Real files, staged by a launched agent, which
  runs only with ``--config``. Its ``service`` resource downloads two 1 degree
  GFS files from Amazon Web Services, about 90 MB.
* ``test_input_data_from_prompt.py`` - Real requests from prompts, read by a
  real LLM, which runs only with ``--config`` and ``CHILTEPIN_TEST_LLM_ENV``,
  as ``test_mpas_mesh_from_prompt.py`` does. It downloads nothing.

MPAS Model Agent Tests
----------------------

The MPAS model agent's tests run without ``--config``, with its downloads and
builds stood in, except the last:

* ``test_mpas_model_agent.py`` - The agent's actions. It also runs the scripts
  of the download and build tasks, in a temporary directory, with stand-ins for
  ``wget`` and ``cmake``.
* ``test_mpas_model_geog.py`` - The GEOG data install. It also runs the
  download task's script, with a stand-in for ``wget`` and small datasets.
* ``test_mpas_model_static_agent.py`` - The static fields' actions and task,
  with uwtools' ``mpas_init`` driver stood in.
* ``test_mpas_forecast.py`` and ``test_mpas_model_forecast_agent.py`` - The
  forecast's time step, streams and files, and the ``forecast`` action, with
  the task stood in.
* ``test_mpas_initial.py`` and ``test_mpas_model_init_agent.py`` - Reading
  ungrib records, the options of the initial and boundary conditions steps, and
  the ``make_ics`` and ``make_lbcs`` actions, with the task stood in.
* ``test_mpas_model_install.py`` - A real build of MPAS by a launched agent,
  which runs only with ``--config``. The ``service`` resource downloads MPAS's
  source and its MPAS-Data tables from GitHub. The ``compute`` resource builds
  both cores, which needs CMake, C and Fortran compilers, MPI and PnetCDF, and
  takes a few minutes. The ``service`` resource also needs git, python3 and
  internet access to GitHub. The test makes git unable to reach any server
  from the ``compute`` resource, which is what MPAS's build would use the
  network for, as on a cluster whose compute nodes have no internet.
* ``test_mpas_model_make_static.py`` - Real static fields of a small regional
  mesh, made by a mesh agent and a model agent, which runs only with
  ``--config`` and ``CHILTEPIN_TEST_GEOG``. The variable names the directory of
  the GEOG data, which is downloaded into it if it is not there, 2.3 GB that
  unpack to 30 GB. A directory that has the data already is used as it is,
  such as one from an earlier run, which saves the download. The test runs
  ``init_atmosphere`` on the ``mpi`` resource, which needs MPI and PnetCDF
  there. It also makes the files with the optional datasets, and checks an
  option in the wrong namelist group fails with the log's end. Each run takes
  about four minutes, since reading the data dominates even a small mesh. CI
  sets the variable on the latest Python only.
* ``test_dataflow.py``, ``test_manifest.py`` and
  ``test_mpas_experiment_agent.py`` - Running steps as data flow, the JSON
  record of their events, and the MPAS experiment agent's ``run_experiment``
  and ``spec_from_prompt``, with the step agents' handles stood in.
* ``test_mpas_experiment_prompt.py`` - Making an experiment's spec from what
  the agents read from a prompt, and a template: the output interval of the
  prompt's words, and the ranks of a mesh's cells.
* ``test_mpas_experiment.py`` - A real 6 hour regional experiment, run by an
  experiment agent through launched mesh, input data, WPS, model, MPASSIT, UPP
  and plot agents, which runs only with ``--config`` and ``CHILTEPIN_TEST_GEOG``, as
  ``test_mpas_model_make_static.py`` does. The input data agent's ``service``
  resource downloads two 1 degree GFS files from Amazon Web Services, about
  90 MB, the WPS agent builds WPS and runs ``ungrib``, and the model agent
  makes the static fields, and the conditions and the forecast on 4 ranks,
  with the ``convection_permitting`` suite and the Thompson tables it makes for
  it, and the MPASSIT agent builds MPASSIT, which needs ESMF on the ``compute`` and
  ``mpi`` resources, and interpolates the forecast's history times on 2 ranks,
  with no values missing on the grid it derives from the mesh, and checks the
  fields UPP reads that the forecast's streams write besides MPAS's defaults.
  The UPP agent builds UPP, with the libraries the platform configuration's
  ``upp_environment`` loads, which must include ``wgrib2``, whose statistics
  the test reads, and writes the GRIB2 files of each time on 2
  ranks, and the test checks every message of the ``thompson`` control file is
  written, the inputs the variable profile supplies are read, and the fields
  made from them are physical. The plot agent downloads its map layers and
  draws every map of each time, and the test checks each is an image. The
  test checks the log and manifest, runs the experiment again, to check every
  step is reused, and checks an
  unstable time step is refused by the forecast step. With the model agent's
  handle it checks too few first-guess levels fail with MPAS's error, and runs
  a forecast with the UGWP drag and the ``mesoscale_reference`` suite. It takes
  about 40 minutes, 11 of them making the Thompson tables.

MPASSIT Agent Tests
-------------------

The MPASSIT agent's tests run without ``--config``, with MPASSIT stood in.
``test_mpas_experiment.py`` builds and runs it for real.

* ``test_mpas_mpassit_config.py`` - Times, variable lists, target grids,
  missing values, and uwtools' MPASSIT configuration
* ``test_mpas_mpassit_agent.py`` - The agent's actions
* ``test_mpas_variables.py`` - The profile of variables a forecast writes for
  MPASSIT and UPP, reading an MPAS Registry, and what it adds to a forecast's
  streams

UPP Agent Tests
---------------

The UPP agent's tests run without ``--config``, with UPP stood in.
``test_mpas_experiment.py`` builds and runs it for real.

* ``test_upp_control.py`` - Control files, the fields left out of them, UPP's
  preprocessor, which a stand-in written in ``perl`` takes the place of, and
  what a run wrote
* ``test_upp_mpas.py`` - The fields left out for MPAS and each microphysics,
  the control files of an install, and uwtools' UPP configuration
* ``test_upp_agent.py`` - The agent's actions

Plot Agent Tests
----------------

The plot agent's tests run without ``--config``. The ``test`` extra installs
the ``plots`` extra, so they write small UPP files with ecCodes, on each grid
MPASSIT can write, and draw their maps, over small stand-ins for the map
layers. ``test_mpas_experiment.py`` draws the maps of a real forecast.

* ``test_plots_specs.py`` - The maps of ``maps.yaml``, their levels, colors
  and conversions, and the checks of the file
* ``test_plots_draw.py`` - Finding fields in GRIB2 files, grids and their
  projections, drawing each map, and the script the agent's task runs
* ``test_plots_agent.py`` - The agent's actions, with its tasks stood in, and
  its install's scripts

WPS Agent Tests
---------------

The WPS agent's tests run without ``--config``, with WPS and ``ungrib`` stood
in, except the last:

* ``test_wps_ungrib_config.py`` - Reading input data manifests, choosing
  Vtables, and uwtools' ungrib configuration
* ``test_wps_agent.py`` - The agent's actions
* ``test_wps_ungrib.py`` - A real build of WPS and runs of ``ungrib``, by a
  launched agent, which runs only with ``--config``. A
  launched input data agent's ``service`` resource downloads two 1 degree GFS
  files from Amazon Web Services, about 90 MB, and WPS's source from GitHub.
  The ``compute`` resource builds WPS, which needs CMake 3.20 or newer, and C,
  C++ and Fortran compilers, with a Fortran compiler the agent has settings
  for, and runs ``ungrib`` twice, the second time reusing the first run.

Docker Container Testing
------------------------

When running tests in the Docker container, you may need to adjust the 
``cores_per_node`` setting in the configuration file to match the number of cores 
allocated to Docker on your system.

See :doc:`container` for more information on using the Docker environment.
