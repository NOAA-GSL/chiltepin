# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **MPAS Mesh Agent**: New built-in agent, `chiltepin.agents.mpas.MeshAgent`, that makes
  MPAS meshes with its tasks on a `service` resource, for downloads and prompts, and a
  `compute` resource, for builds
  - `generate_mesh` downloads a precomputed global mesh, at any of 16 resolutions from
    480km to 3km, and names it as requested. A download that fails in a way that may not last
    is tried 3 times
  - A mesh's file is a static file, `<name>.static.nc`, which has the static fields MPAS
    interpolates from geographic data, or a grid file, `<name>.grid.nc`, which has the mesh
    only, and the result has `static` or `grid` to match. Downloaded meshes, and cuts of them,
    are static files. Meshes the agent makes are grid files, and so are cuts of them, unless
    a static file was made beside the made mesh's grid file when they are cut, in which case
    they are cut from it and are static files
  - Reuses an existing mesh made from a matching request, as each finished mesh records,
    making only the partitions and plot it lacks, and with `overwrite=True` makes it again
    in place of whatever has its name, leaving the old mesh if the new one fails
  - Partitions the mesh graph with Metis for each MPI rank count a request's `ranks` lists, such
    as those of the steps that will run on it (`install_metis`, `partition_mesh`). The clones of
    GKlib, which Metis needs, MPAS-Tools and MPAS-Limited-Area are tried 3 times, since a
    connection to GitHub can time out
  - Makes rectangular regional meshes at any resolution with MPAS-Tools' `project_hexes`,
    optionally rotated with `grid_rotate`
  - Cuts circle, ellipse, polygon and latitude-channel regional meshes from a global mesh
    with MPAS-Limited-Area's `create_region`, at any resolution a global mesh can be made at,
    from the downloaded or made global mesh of that resolution. The result's `source` names
    that mesh and, for a made one, points to its quality report
  - Draws an image of a mesh with `plot_mesh`, or with `"plot": True` in a request, where a
    plot that fails does not fail the request. A refined global mesh has its regions tinted
    and outlined, each in its own color, its non-hexagons colored by shape, and a legend, and
    gets one image per top-level region, so `plot_mesh` returns a list of paths and the
    request's result has `plots`. Cell edges fade out as cells get too small to see. The
    legend gives the request's resolutions as it writes them
  - Makes global meshes at any resolution from 0.91km to 5120km, with `generate_mesh`, as Duda's
    "Generating meshes for MPAS-Atmosphere" describes: `sphtri_subdiv` divides an icosahedron,
    JIGSAW meshes the sphere from its points, and `mkgrid`, run on an `mpi` resource, makes the
    MPAS mesh, which has 12 pentagons and otherwise hexagons, and a quality warning says if
    it does not. If `mkgrid` leaves out the `mesh_config` attribute, the agent writes it from
    the `SaveConfig` file it gave `mkgrid`. The 16 UCAR resolutions are still downloaded. A made
    mesh's result has `generated`, how it was made, and `quality`, its quality report, and a
    mesh with errors in its report is not kept. A prompt can ask for one too. A made mesh is
    kept once in `mesh_data_dir/made`, which global meshes and cuts at its resolution share
  - Makes variable-resolution global meshes with `refinements`: circles, ellipses and convex
    polygons of finer cells in a background, with transitions sized for a size gradient of
    `0.03 / transition_scale`, as the `mpas_jigsaw` repository's `hfun.py` does. JIGSAW starts
    from icosahedral points in the cores and the background, so nearly all their cells are
    hexagons, and the quality report counts non-hexagons by zone. Regions can be nested up
    to 5 levels, each with its transition inside its parent's core. A refined mesh is kept
    once in `mesh_data_dir/made`, which global requests and cuts with its regions share
  - Refinements can be bands of latitude, `channel` blocks with `upper_lat` and `lower_lat`,
    holding any region, and inside only other bands. A prompt can ask for them, as "30 km over
    the tropics", and a top-level band's plot is a flat map of its latitudes
  - Cuts a `create_region` regional mesh from a refined global mesh, when a request has both
    `refinements` and `regional.create_region`, so the regional mesh keeps the finer cells.
    A cut clearly apart from every region is refused before anything is made, and the
    result's `cut_regions` says how much of each region's core the cut holds. Its quality
    report counts the cut's boundary layers as a zone of their own. Its plot
    outlines the regions on the flat map. A cut whose refined global mesh has no
    `mesh_config` to copy has `cut_warning` in its result, since it can then show no regions
  - Installs the tools that make global meshes, JIGSAW, `mkgrid` and `sphtri_subdiv`, on
    demand, with `install_jigsaw`, `install_mkgrid`, `install_sphtri_subdiv` and
    `install_global_mesh_tools`, each recording the commit it was built from. JIGSAW comes
    from GSL's fork, `NOAA-GSL/jigsaw`, which stores its marks in `signed char` so that it
    works on ARM, where plain `char` is unsigned
  - Checks a mesh with `check_mesh_quality`: errors for connectivity, Voronoi and area
    inconsistencies and the 12 pentagons a closed mesh needs, and warnings for red flags in
    cell shapes and size changes, which the user weighs. It writes `<name>.quality.json`
  - Makes the mesh a prompt such as "a 15 km mesh of Japan" describes, when a request has a
    `prompt` and the `model` that reads it. An LLM reads the prompt, the places are looked up
    in Natural Earth, and in Nominatim with the agent's `nominatim_contact`, and the region is
    fitted to a shape. `mesh_config_from_prompt` reads a prompt without making the mesh, and
    returns the request as `mesh_config`, with any `fallback` and `merged`. The
    mesh is a `project_hexes` rectangle unless the prompt names `create_region` or a shape only
    it cuts, and a region `project_hexes` cannot make is cut instead, with `fallback` in the
    result saying why, unless the prompt names `project_hexes`. A prompt can ask for
    refinements, nested or side by side, in a global or limited area mesh, such as "3 km
    over Colorado inside 15 km over the contiguous US". Each is a polygon around its places
    unless the prompt names a shape, or too wide for one, a resolution it leaves out is 4
    times its coarsest child's, or 3 for a small region, and a limited area is a refinement
    holding the others, cut from the refined global mesh. Refinements that cannot be made
    together are checked on `compute` while the prompt is read, and the model is asked
    once more, as for a place it did not put inside the one holding it. Siblings of one
    resolution that are too close are merged into one, as for 3 km over Texas and Oklahoma,
    and the result's `merged` says so. Answers small models
    give in the wrong fields, such as a global mesh's refinement as the mesh's own places,
    are read as the prompt means them, as is a refinement over the world, or over every
    continent for a prompt that names none, which is the mesh itself. An answer whose
    refinements break the rules of nesting, such as a band inside another shape, is told
    to the model, which is asked once more. What cannot be made, such as refinements with
    `project_hexes` or in a latitude band, is refused with the reason
  - Builds each tool once in `work_dir`, at the versions `metis_version`,
    `mpas_tools_version` and `limited_area_version` choose, and checks each request before
    installing or downloading anything
  - `generate_mesh`'s result has `cells`, the mesh's number of cells, from its graph file
- **Input Data Agent**: New built-in agent, `chiltepin.agents.data.InputDataAgent`, that
  finds and stages the input data of model runs, from GFS, HRRR and RAP on AWS and NOMADS
  - `resolve_input_data` checks a request for a run's initial or boundary conditions, or both,
    for one initialization time or a range of them, against the agent's catalog of sources,
    and lists every file with where it is staged, under `<output_path>/<yyyymmddhh>/ics` and
    `lbcs`. It refuses hours a grid lacks and cycles that have not run, before any store is
    asked
  - Asks the stores which has each file with HEAD requests on the `service` resource, and
    takes each file from the first store that has it, telling a store that cannot answer from
    one without the file, and no longer asking a store that fails for 3 files in a row
  - `fetch_input_data` stages the files on the `service` resource: each is downloaded or
    copied to a `.part` file, resumed if it is cut off, checked against its store's size and
    MD5 and as GRIB2, and renamed into place. Files already staged are kept, a file that fails
    at one store is taken from the next, and each run gets an `input_data.json` of its files. A
    request that cannot stage every file stages the others and raises, unless it allows that
  - A request's `stores` can include its own, with a `url` or a `path` template, whose files
    are copied
  - HRRR (`wrfprs`, `wrfnat`) and RAP (`wrfnat`, `awp130pgrb`, `awip32`), from AWS and NOMADS.
    The catalog's forecast hours can depend on the hour of a cycle, as HRRR's and RAP's
    longer runs four times a day do, and a request is checked against its cycles' hours
  - Reads a request from a prompt, such as "data to initialize a 48 hour limited-area forecast
    at 12Z yesterday", with `input_data_request_from_prompt`, or a `prompt` in a request to
    `resolve_input_data` or `fetch_input_data`. An LLM copies the day as the prompt says it,
    such as "yesterday" or "last tuesday", and the agent works out the time, in the time zone
    the prompt names. What the prompt does not say is given a default, which the result
    reports, and a request that cannot be made is told to the model, which is asked once more
- **MPAS Model Agent**: New built-in agent, `chiltepin.agents.mpas.ModelAgent`, that builds
  MPAS-Atmosphere and, in later releases, runs it
  - `install_mpas` downloads MPAS 8.4.2 and its MPAS-Data tables on the `service` resource,
    checking the source against the SHA-256 in the release's notes, and builds both cores,
    `init_atmosphere` and `atmosphere`, on the `compute` resource with MPAS's CMake build, in a
    directory the caller gives, such as an experiment's own. CMake finds the compilers, MPI and
    PnetCDF. MPAS's CMake clones two physics repositories each time it is configured, so the
    `service` resource checks them out and replaces MPAS's `checkout_externals` script with
    one that does nothing, and the `compute` resource needs no network. `.installed` records
    the compilers and the repositories' commits
  - `install_geog` downloads the geographical data `init_atmosphere` interpolates to a mesh,
    UCAR's `mpas_static` bundle, 2.3 GB to download and 30 GB unpacked, on the `service` resource,
    checking each download's SHA-256. Optional datasets can be added. A site's copy that has the
    datasets is used as it is. `geog_dir` has no default, so experiments can share one
  - `make_static` makes a mesh's static fields, `<name>.static.nc`, from its `<name>.grid.nc`,
    through uwtools' `mpas_init` driver on one rank of the `mpi` resource, as the MPAS user
    guide says the step must run, and records what made them in
    `<name>.static.json`. The options are fixed for the static step and a request's `namelist`
    overrides them. The optional datasets they read are downloaded, and `config_native_gwd_gsl_static`
    also writes `<name>.ugwp_oro_data.nc`. The files are renamed into place once the step
    succeeds. The same options reuse the files
  - `make_ics` and `make_lbcs` make a run's initial and lateral boundary conditions, `init.nc`
    and a `lbc.YYYY-MM-DD_HH.00.00.nc` for each time, on the `mpi` resource, from the WPS agent's
    `ungrib.json`, through uwtools' `mpas_init` driver. The boundary conditions take the mesh,
    vertical levels and first-guess options from the initial conditions. Each run is in a new
    directory that replaces `run_dir` once the step succeeds, and an identical request is
    reused. Only GFS data is supported, since MPAS could not read the RAP and HRRR files
  - `forecast` runs the model from the initial conditions and, on a regional mesh, the boundary
    conditions, on the `mpi` resource, through uwtools' MPAS driver, with the request's
    `physics_suite`, `mesoscale_reference` by default or `convection_permitting`, and writes
    history and diagnostics files at the request's intervals. A forecast with the Thompson
    microphysics makes the install's Thompson tables first, with MPAS's own program, if it lacks
    them. History
    files also have the soil layers' depths and the terrain, which MPASSIT reads. The
    time step is checked to divide an hour and to be at most 6 s per km of the mesh's spacing,
    and by default is the longest that does. The UGWP drag options read the mesh's
    `ugwp_oro_data` file and the GEOG data's `ugwp_limb_tau.nc`. The agent needs the `mpas`
    extra for it
  - `ranks_per_node` sets how many MPI ranks of a run go on each node of the `mpi` resource
- **MPAS Experiment Agent**: New built-in agent, `chiltepin.agents.mpas.ExperimentAgent`, that
  runs an MPAS forecast from end to end through the handles of launched mesh, input data, WPS,
  model, MPASSIT and, optionally, UPP agents
  - `run_experiment` makes the mesh, stages the GFS data, makes the static fields beside the
    mesh, once for the experiment, ungribs the data, makes the initial and, on a regional mesh,
    lateral boundary conditions, runs the forecast, and interpolates it to a regular grid with
    MPASSIT, each step as soon as the steps it needs are done, so the mesh's branch and the
    data's go on at once. It makes each step's request from the spec and the results of the
    steps it needs. The initial and boundary conditions, the forecast and MPASSIT each have
    their own MPI ranks, `ics_ranks`, `lbcs_ranks`, `forecast_ranks` and `mpassit_ranks`,
    which the mesh is partitioned for. With a UPP agent, UPP writes GRIB2 files from
    MPASSIT's, on `upp_ranks`. A step whose needed step failed is
    skipped. Each step's agent reuses what it has done, so an experiment run again does only
    what is not done
  - `<cycle>/experiment.log` logs each step's events as they happen, and
    `<cycle>/experiment.json` records the spec and each step's state, the steps it needs, its
    arguments, and its result or error, for tools to read. A failed run's error gives both
    paths. `run_experiment` returns the state and each step's state, needs, times, error
    and whether it was reused, with both paths, so a long run's result, without every
    map's path, is small enough for the exchange
  - `spec_from_prompt` makes an experiment's spec from a prompt, such as "a 48 hour forecast
    on a 12 km mesh over central Europe from 12 UTC on September 12, 2024, with hourly
    output", and a template of what the prompt leaves out. The mesh agent reads the prompt
    for the mesh and the input data agent for the cycle, the length and the boundary
    conditions' interval, at once, with an LLM; the output interval is read from the
    prompt's words. The mesh is made first, so the forecast's ranks are worked out from its
    cells, by default a rank for each 800, filling whole nodes, at least one, but with no
    fewer than 100 cells a rank. The spec is checked before the mesh is made, and returned
    for `run_experiment`, which reuses the mesh
- **MPASSIT Agent**: New built-in agent, `chiltepin.agents.mpas.MPASSITAgent`, that builds
  MPASSIT and interpolates an MPAS forecast to a regular grid with it, in WRF's form, for UPP
  - `install_mpassit` downloads MPASSIT on the `service` resource and builds it on the
    `compute` resource with its CMake build, which needs ESMF, in a directory the caller gives,
    such as an experiment's own. It builds NOAA-GSL's `gsl/develop` at `58fc18d`, from
    `christopherwharrop-noaa/MPASSIT` at `480add9`, which fixes the staggered `V` wind's
    unmapped points that `gsl/develop` leaves missing, and the units of `W`, which it left
    unset, so MPASSIT hung on more than one rank on some forecasts' files
  - `run_mpassit` runs MPASSIT on the `mpi` resource for each time a forecast wrote a history
    and a diagnostics file, at once, through uwtools' MPASSIT driver. MPASSIT's variable lists
    leave out the variables the forecast's files do not have. A regional mesh's default target
    grid is a Lambert conformal grid inside the mesh's interior cells, at its finest spacing,
    and a global mesh's a global latitude-longitude grid, and a request can give its own,
    which is checked before anything is built. The
    record counts the values MPASSIT left missing. A run of the same forecast, grid and MPASSIT
    is reused
- **UPP Agent**: New built-in agent, `chiltepin.agents.upp.UPPAgent`, that builds UPP and
  writes GRIB2 files with it from the MPASSIT agent's files of an MPAS forecast
  - `install_upp` downloads UPP on the `service` resource and builds it on the `compute`
    resource with its CMake build, with the libraries UPP lists, in a directory the caller
    gives. It builds NOAA-EMC's `develop` at `394e2f9`, from `christopherwharrop-noaa/UPP` at
    `c2dfdbf`, which fixes its MPAS reader's copy of the staggered `U` wind past the end of
    its array, which crashed UPP on more than one rank. It makes a control file for each
    microphysics, with UPP's own preprocessor, from UPP's RRFS MPAS control file
  - UPP reads an input its file lacks as zero, and assumes the Thompson microphysics for every
    MPAS forecast, so the control files leave out the fields that need what the MPAS release
    or its suites do not have, such as GSL MPAS's precipitation buckets and hourly maxima,
    smoke and aerosols, and number concentrations, and, for WSM6, also the fields of the
    Thompson scheme's numbers and of the MYNN boundary layer, which every cloud cover field is
    made from for MPAS. Each field is listed with why. The `thompson` file has 152 of RRFS's
    202 fields and the `wsm6` file 136
  - `run_upp` runs UPP on the `mpi` resource on each of MPASSIT's files, at once, through
    uwtools' UPP driver, with the control file of the forecast's microphysics, one OpenMP
    thread a rank, and any number of ranks, and refuses a forecast with another microphysics.
    The record names the inputs UPP did not find, and counts the messages of each file. A run
    of the same MPASSIT files, microphysics, control file and UPP is reused, and an install
    whose control files leave out other fields is built again
- **Variables for UPP**: A forecast's history files, and MPASSIT's variable lists, have the variables UPP reads from MPASSIT's files that MPAS's and MPASSIT's own lists
  lack: the surface roughness and friction velocity, the soil and vegetation types, the
  precipitation of each time step, the 3D radar reflectivity, the downward shortwave
  radiation, the boundary layer fields of the MYNN scheme, and, which RRFS2's lists lack, the
  downward longwave radiation, the ground heat flux, the surface albedo and emissivity, the
  sea ice, the leaf area index, the underground runoff, the convective precipitation of each
  time step and the frozen fraction of precipitation, which UPP otherwise reads as zero, among
  others. Only which MPAS
  variable is each field UPP reads is chosen by hand, in a profile that maps WRF names to MPAS
  variables and does not depend on the MPAS version: `install_mpas` keeps the Registry its
  build made, and a forecast asks only for the profile's variables that Registry has and MPAS's
  stream lists do not write already. Each variable of MPASSIT's lists and of the profile goes
  in the list of the file that has it, by its dimensions there, or is left out. `forecast.json` records the variables asked for, so a forecast made without them is not
  reused, and a review command lists more variables UPP reads that a Registry has. An MPAS
  install made before `install_mpas` kept the Registry is built again
- **ESMF in Test Configurations**: The test platform configurations load spack-stack's `esmf`
  module, which MPASSIT is built and run with, and put `PYTHONPATH` back afterwards, since the
  module's own Python packages keep the workflow's Python from importing numpy
- **WPS Agent**: New built-in agent, `chiltepin.agents.wps.WPSAgent`, that builds WPS's
  `ungrib` and runs it on the input data agent's files
  - `install_wps` downloads WPS 4.7.0 on the `service` resource and builds it without WRF on
    the `compute` resource, with WPS's CMake build and the GRIB libraries it bundles, in a
    directory the caller gives, such as an experiment's own. CMake finds the compilers, from
    `FC` and `CC` or `PATH`, and the agent gives WPS the flags it needs for the Fortran
    compiler found (GNU, Intel oneAPI and Classic, NVHPC and PGI, and Cray), in place of
    `configure_new`'s stanzas, one compile at a time by default, `build_jobs`, since more can
    race on a Fortran module file. `.installed` records the compilers
  - `run_ungrib` reads a run's `input_data.json` and runs `ungrib` once, on its ICs and LBCs
    together, through uwtools' ungrib driver, with WPS's Vtable for the source and grid or a
    request's own, which is copied into the run. It runs in a new directory that replaces
    `run_dir` only once every intermediate file is there
  - Each run's `ungrib.json` records the WPS version, the Vtable and GRIB files it read, with
    their MD5s, and the intermediate files it made. A run of the same files, Vtable and WPS
    version is reused unless `overwrite=True`
- **Plot Agent**: New built-in agent, `chiltepin.agents.plots.PlotAgent`, that draws maps of
  the UPP agent's GRIB2 files, for people to look at
  - `plot_upp` draws GSL pygraf's maps of each time, on the `compute` resource, with its
    titles, colors, contour levels, units and overlays: 34 maps of the surface, convection,
    clouds and upper air, such as 2 m temperature with 10 m wind barbs, composite
    reflectivity, CAPE, helicity, cloud cover, and 500 mb vorticity with height contours.
    The maps, and the GRIB2 numbers of their fields, are in `maps.yaml`
  - Maps are drawn in the projection of the files' grid: Lambert conformal, polar
    stereographic, Mercator or latitude-longitude. A map whose fields UPP did not write, such
    as cloud cover with WSM6, is skipped, and the record says why. A run of the same UPP files,
    drawn by the same maps and code, is reused
  - `install_plotting` downloads the Natural Earth coastlines, borders and states the maps
    draw on the `service` resource, and checks the `compute` resource can draw
  - The experiment agent draws the maps as its last step, given a `plot_agent`
- **`plots` Extra**: `chiltepin[plots]` holds the packages the plot agent's tasks use to read
  GRIB2 files and draw maps: ecCodes and its library, numpy, matplotlib, cartopy and shapely.
  The `test` extra includes it
- **`mpas` and `llm` Extras**: `chiltepin[mpas]` holds the packages the mesh agent's tasks use
  to read, cut and plot meshes and to look up regions, and `chiltepin[llm]` holds instructor,
  litellm, pydantic and boto3, for asking an LLM for structured answers. The `test` extra
  includes both
- **Concurrent Container Clusters**: Several Docker Compose clusters can run at once, each
  with its own Compose project name (`-p`), which keeps its network and volumes apart, and
  its own `CLUSTER_NAME`, which names its containers. No host ports are published.
  `docker/generate-compose.py` writes a Compose file for 1 to 10 compute nodes
- **Non-Interactive Login**: `chiltepin login --non-interactive`, and
  `endpoint.login(interactive=False)`, never prompt for authentication, for CI
- **Endpoint Status**: `endpoint.is_online()` says whether an endpoint is online to the
  Compute service
- **`unified-workflow-tools` Dependency**: `unified-workflow-tools>=2.22.0`
- **Test Dependencies**: The `test` extra declares `pillow` and `requests`, which the tests
  import directly. They were installed only as dependencies of matplotlib and globus-sdk

### Changed
- **Agents Package**: `chiltepin.agents` is now a package, ready for built-in agents. Imports
  from `chiltepin.agents` are unchanged
- **Single Login Flow**: `chiltepin login` asks for the Compute, Transfer and Academy Exchange
  scopes in one authorization, and keeps all tokens in the shared Compute-compatible token
  store. `data.transfer` and `data.delete` use that login without prompting.
  `endpoint.get_chiltepin_apps()` is replaced by `endpoint.get_chiltepin_app()`
- **Python Versions**: Requires Python 3.11.4 or later. Python 3.10 reached its end of life in
  October 2026, and uwtools 2.22 no longer supports it
- **Endpoint Start and Stop**: `endpoint.start()` also waits until the Compute service reports
  the endpoint online, within its timeout. `endpoint.stop()` raises `RuntimeError` if the
  endpoint's configuration cannot be loaded or it fails to stop
- **AgentRuntime**: Gets executor names from the Workflow's DataFlowKernel
- **Reserved Agent Arguments**: `@chiltepin_agent` raises `TypeError` for a behavior whose
  `__init__` has an `agent_workflow_config`, `agent_workflow_include` or
  `agent_workflow_run_dir` argument. The agent keeps those for itself, so the behavior's
  argument silently never got its value
- **Dependency Updates**: `academy-py>=1.0.0`, and `globus-compute-sdk` and
  `globus-compute-endpoint` 4.14.0 or later, which fixes a psutil bug
- **Test Containers**: CI installs Python in the test cluster with uv instead of the
  deadsnakes PPA, once for the whole cluster

### Removed
- **Transfer Clients**: `data.transfer_task()` and `data.delete_task()` no longer take a
  `client` argument. They use the shared login

### Fixed
- **Tasks Sent at Once to a New Endpoint Configuration**: Globus Compute answers tasks with
  HTTP 409, `RESOURCE_CONFLICT`, when they come for a user endpoint it is still starting,
  such as two agents' first tasks at once on resources of the same new configuration. The
  executor then sent no more tasks. Tasks that get a 409 are sent again, after 1, 2, 4, 8,
  16 and 32 seconds, which Globus Compute asks for, since it took none of them. A conflict
  that lasts past them is raised, as before
- **Errors That Cannot Be Sent**: An agent action's error that cannot be unpickled, such as
  a Globus SDK `GlobusAPIError`, which needs the HTTP response it was made from, reaches
  the caller as a `RuntimeError` with its type and message. The caller could not read it,
  so it got Academy's unpickling error, or, through another agent, waited for ever. The
  agent logs the error with its traceback. An error a `@python_task` raises on a worker
  that cannot be unpickled still does not reach the agent, since Parsl cannot read it
- **Metis on RHEL**: The MPAS mesh agent builds Metis on systems such as RHEL, where GKlib
  installs its library in `lib64`, which Metis did not link from, so the build failed
  with `cannot find -lGKlib`. GKlib's library is linked into `lib` too
- **Agent Signatures**: `@chiltepin_agent` agents and their actions show their real
  arguments to `inspect.signature()` and in the API reference, instead of
  `(*args, **kwargs)`. An agent shows its behavior's arguments followed by the keyword-only
  `agent_workflow_config`, `agent_workflow_include` and `agent_workflow_run_dir`
- **Shutdown Warning**: Manager shutdown no longer warns that it canceled pending Parsl tasks.
  Parsl cannot cancel them, so shutdown waits for them
- **Cancelled Actions**: A cancelled agent action waits for its running Parsl tasks to end
  before it raises the cancellation, so it keeps its locks until then, and a new call cannot
  start a run beside them. Parsl cannot cancel the tasks, which run to their end either way
- **Workflow Logger Test**: Fixed a bug in the workflow logger cleanup test

[Unreleased]: https://github.com/NOAA-GSL/chiltepin/compare/v0.1.7...HEAD

## [0.1.7] - 2026-07-08

### Changed
- **Agent Module Refactoring**: Reorganized agent system for better maintainability
  - Split monolithic `agents.py` into three focused modules:
    - `agents.py`: Core decorators and agent definition logic
    - `agent_runtime.py`: Runtime management and execution (renamed from `AgentSystem`)
    - `manager.py`: Workflow-aware manager (renamed from `ChiltepinManager`)
  - Renamed `ChiltepinManager` → `Manager` for clearer API semantics
  - Renamed `AgentSystem` → `AgentRuntime` to better reflect its purpose
  - Updated documentation and examples to reflect new module structure
- **Docker Container Naming**: Renamed Docker containers to avoid collisions with other development environments
- **Dependency Updates**: Updated dependency versions to match current implementation requirements
- **Endpoint Management**: Replaced fork-based endpoint start with new `--detach` option
  - More robust endpoint lifecycle management
  - Better process handling on Linux platforms
  - Improved reliability for long-running endpoints

### Fixed
- **Globus Compute Compatibility**: Fixed API usage errors to support latest Globus Compute versions
  - Updated minimum `globus-compute-sdk` and `globus-compute-endpoint` versions to support Globus SDK API changes
  - Resolved authentication and endpoint registration issues with newer Globus APIs
- **Dependency Compatibility**: Fixed issues introduced by newer package versions
  - Resolved module path handling issues
  - Fixed serialization problems with exceptions during data transfers
  - Improved error handling for transfer failures
- **Test Reliability**: Increased timeout for Globus Compute endpoint start in tests to reduce flakiness

[0.1.7]: https://github.com/NOAA-GSL/chiltepin/releases/tag/v0.1.7

## [0.1.6] - 2026-04-07

### Changed
- **Decorator Robustness**: Hardened `@chiltepin_agent` inheritance and validation logic
  - Double-decoration now raises a clear `TypeError` instead of silently misbehaving
  - Inheritance check uses `__dict__` instead of `getattr` so error messages always name
    the actually-decorated ancestor rather than an intermediate inheriting class
  - `ChiltepinManager.launch()` now detects and rejects undecorated subclasses of decorated
    agents with a helpful error message guiding users to the correct pattern
- **Documentation Accuracy**: Corrected agent documentation examples
  - `@agent_loop` methods described more precisely: they are ordinary async methods that are
    only *automatically scheduled and lifecycle-managed* when deployed as agents
  - Fixed synchronous test function using `await` (missing `async def`)
  - Added missing `import asyncio` to code examples that use `asyncio.sleep()`
  - Wrapped bare `await` statements in examples inside proper `async def` functions
  - Fixed docstrings on `@agent_loop` methods from "only runs when deployed" to
    "runs automatically when deployed"
- **Test Correctness**: Fixed and strengthened agent test suite
  - `test_agent_inheritance_pattern`: renamed internal `BaseAgent` to `BaseBehavior` to
    reflect that it is an undecorated behavior class, not an agent
  - `test_agent_inheritance_pattern` and `test_agent_multiple_inheritance_mixin_pattern`:
    added assertions that undecorated and private helper methods are absent from the
    decorated agent wrapper class (not just absent from the action registry)
  - Both tests now also assert helper methods are present on their original behavior/mixin
    classes, confirming the decorator leaves them untouched
  - `test_agent_actions_can_call_unexposed_helpers`: test now instantiates the wrapper and
    exercises the action method directly rather than only checking the bare behavior instance

### Added
- **New Test Coverage**
  - `test_agent_actions_can_call_unexposed_helpers`: verifies that exposed actions can call
    private and public helper methods internally via the behavior instance
  - `test_double_decorating_agent_raises_error`: verifies applying `@chiltepin_agent` twice
    raises a descriptive `TypeError`
  - `test_launching_undecorated_subclass_of_decorated_agent_raises_error`: verifies
    `ChiltepinManager.launch()` rejects undecorated subclasses of decorated agents
- **Documentation**: Added note on helper methods in `agents.rst` explaining that unexposed
  methods remain callable internally by action methods

[0.1.6]: https://github.com/NOAA-GSL/chiltepin/releases/tag/v0.1.6

## [0.1.5] - 2026-04-02

### Added
- **Agent System Integration**: Added support for stateful agent-based workflows with Academy Agents
  - `@chiltepin_agent` decorator to wrap Python classes as Academy agents
  - `@agent_action` decorator for exposing methods as agent actions (supports sync and async)
  - `@agent_loop` decorator for background loops (requires async methods)
  - `AgentSystem` helper class for simplified agent management
  - `ChiltepinManager` custom manager supporting workflow configuration at launch time
  - Comprehensive agent documentation and examples
  - Full test suite with 100% coverage of agent module
- **Enhanced Workflow API**: `Workflow` now accepts `None` for default configuration
  - `Workflow()` or `Workflow(None)` creates default local executor automatically
  - More intuitive API for simple use cases
  - Fully backward compatible with existing code

### Changed
- **Validation Improvements**: Added comprehensive decorator validation
  - Detects and rejects mixed usage of Academy and Chiltepin decorators
  - Validates `@agent_loop` methods are async with correct signature
  - Clear error messages guide users to correct decorator usage
- **Documentation Updates**: Enhanced documentation for agent workflows
  - Added agents module to API reference
  - Updated README to mention Academy Agents and agent-based workflows
  - Added documentation for multi-agent deployments on shared filesystems
  - Clarified decorator naming (Chiltepin vs Academy)

### Fixed
- **Collision Prevention**: Auto-generated unique run directories for agents
  - UUID-based naming prevents Parsl directory collisions
  - Important for multi-agent deployments on shared filesystems
- **Runtime Robustness**: Improved action wrapper argument handling
  - Agent actions now accept both positional and keyword arguments
  - Proper forwarding of `*args` and `**kwargs` to underlying methods
- **Test Reliability**: Fixed race condition in loop decorator test
  - Removed racy assertion on initial counter value
  - Test now validates loop functionality without timing assumptions

[0.1.5]: https://github.com/NOAA-GSL/chiltepin/releases/tag/v0.1.5

## [0.1.4] - 2026-03-23

### Changed
- **API Simplification**: Removed `run_workflow()`, `run_workflow_from_file()`, and
  `run_workflow_from_dict()` functions in favor of unified `Workflow` class
  - `Workflow` class supports both context manager pattern (`with Workflow(...)`) and
    explicit lifecycle management (`workflow.start()` / `workflow.cleanup()`)
  - Simplified package exports to only include `Workflow` class
  - Updated all documentation and examples to reflect new API
- **Improved Exception Handling**: Enhanced cleanup robustness with proper exception chaining
  - All cleanup operations are attempted even if some fail
  - Cleanup exceptions properly chained using `__cause__` for full error context
  - User exceptions always take precedence over cleanup exceptions
- **Enhanced State Management**: Workflow state preserved when cleanup operations fail
  - DataFlowKernel and logger handler references preserved on cleanup failure for debugging
  - State only reset after successful cleanup operations

### Added
- Comprehensive test coverage for workflow lifecycle and exception handling scenarios
  - Added 5 lifecycle tests covering state preservation and startup failures
  - Added 8 exception handling tests for cleanup robustness
  - Added 5 tests for user exception precedence
  - Maintained 100% code coverage of workflow module

[0.1.4]: https://github.com/NOAA-GSL/chiltepin/releases/tag/v0.1.4

## [0.1.3] - 2026-03-17

### Changed
- **Clarified Windows is not supported**: Discovered during conda-forge builds that Parsl's
  fork-based multiprocessing is incompatible with Windows
  - Linux: Full support for all features
  - macOS: Task submission and data transfer (endpoint management requires Linux)
  - Windows: Not supported natively; use Docker or WSL2
- Updated all documentation to accurately reflect platform limitations
- Improved error messages in endpoint management to guide users by platform

### Added
- Explicitly declared previously implicit dependencies:
  - `psutil` (used in endpoint management)
  - `pyyaml` (used in configuration)
  - `globus-sdk` (imported directly)

[0.1.3]: https://github.com/NOAA-GSL/chiltepin/releases/tag/v0.1.3

## [0.1.2] - 2026-03-16

### Changed
- Gracefully isolate Linux-only endpoint management features
  - Added platform detection with informative error messages for non-Linux systems
  - Endpoint management (start/stop/configure) now limited to Linux platforms
  - Task submission and data transfer continue to work on all platforms (Linux, macOS, Windows)
  - Enhanced test suite to skip endpoint tests on unsupported platforms
  - Updated documentation to clarify platform support

### Fixed
- Proper handling of `globus-compute-endpoint` import errors on non-Linux platforms
- Improved error messages to guide users on platform-specific limitations

[0.1.2]: https://github.com/NOAA-GSL/chiltepin/releases/tag/v0.1.2

## [0.1.1] - 2026-03-12

### Changed
- Relaxed dependency version constraints for broader compatibility:
  - `globus-compute-sdk>=4.3.0,<4.7.0` (was >=4.5.0,<4.7.0)
  - `globus-compute-endpoint>=4.3.0,<4.7.0` (was >=4.5.0,<4.7.0)
  - `parsl>=2025.12.1` (was >=2026.1.5)
- These versions are tested and compatible with conda-forge distributions

[0.1.1]: https://github.com/NOAA-GSL/chiltepin/releases/tag/v0.1.1

## [0.1.0] - 2026-03-10

### Added
- Initial release of Chiltepin
- Python task decorator (`@python_task`) for workflow tasks
- Bash task decorator (`@bash_task`) for shell command tasks
- Join task decorator (`@join_task`) for task coordination
- Support for MPI tasks
- Configuration management for compute resources
- Support for Parsl executors (HTEX, MPI)
- Support for Globus Compute executors
- Globus endpoint management utilities
- CLI tool for endpoint configuration and management
- Comprehensive documentation at Read the Docs
- Full test suite with 100% coverage of core modules

### Features
- **Task Decorators**: Simple decorators for creating Python and Bash workflow tasks
- **MPI Support**: First-class support for MPI applications with task geometry specification
- **Multi-Executor**: Support for local, HPC (via Slurm/PBS), and Globus Compute execution
- **Resource Configuration**: YAML-based configuration for compute resources
- **Data Transfer**: Integration with Globus for efficient data movement
- **Workflow Context Managers**: Easy workflow initialization with `run_workflow()`

[0.1.0]: https://github.com/NOAA-GSL/chiltepin/releases/tag/v0.1.0
