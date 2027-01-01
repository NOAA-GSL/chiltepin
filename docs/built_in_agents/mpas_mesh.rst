MPAS Mesh Agent
===============

``chiltepin.agents.mpas.MeshAgent`` generates MPAS meshes for use in NWP
workflows. It downloads precomputed global MPAS meshes from UCAR, or makes a
global mesh at any resolution with JIGSAW, generates regional meshes with the
MPAS-Tools ``project_hexes`` program or cuts them from a global mesh with the
MPAS-Limited-Area ``create_region`` program, can partition mesh graphs for MPI
with Metis, can draw images of meshes, and can check a mesh's integrity and
quality. It can also make a mesh from a prompt such as "a 15 km mesh over
Texas", read by an LLM, as described in `Meshes from Prompts`_.

For the API reference, see :doc:`../api/agents/mpas_mesh`.

Requirements
------------

* Chiltepin installed in the agent and task execution environments.
  ``create_region`` regional meshes, plotting and quality checks also need the
  ``mpas`` extra where the agent's tasks run on the ``compute`` resource, which
  installs numpy, netCDF4, matplotlib, cartopy, shapely and pyshp:

  .. code-block:: console

     $ pip install "chiltepin[mpas]"

* Authentication via ``chiltepin login`` before launching the agent.
* Network access to the Academy Exchange from the agent and to UCAR and GitHub
  from the ``service`` resource.
* For partitioning, ``git``, ``wget``, and ``tar`` on the ``service``
  resource, and ``cmake``, ``make``, and a C compiler on the ``compute``
  resource, to download and build Metis.
* For ``project_hexes`` regional meshes, ``git`` on the ``service`` resource,
  and ``make``, a Fortran compiler, and the netCDF-C and netCDF-Fortran
  libraries on the ``compute`` resource, to download and build the
  ``project_hexes`` and ``grid_rotate`` programs from MPAS-Tools. The build
  finds netCDF through ``nf-config`` and ``nc-config``, so these must be on the
  ``PATH`` of the ``compute`` resource, for example by loading the
  netCDF-Fortran module in its ``environment`` setting.
* For ``create_region`` regional meshes, ``git`` on the ``service`` resource,
  to clone MPAS-Limited-Area, and the ``mpas`` extra on the ``compute``
  resource, whose Python runs the ``create_region`` program.
* To install the tools that make global meshes, ``git`` on the ``service``
  resource, and on the ``compute`` resource CMake, a C compiler, a C++ compiler,
  MPI with its C compiler wrapper ``mpicc``, and the PnetCDF library. The build
  finds PnetCDF through the ``PNETCDF`` environment variable, or if that is not
  set through ``pnetcdf-config``, which PnetCDF's module puts on the ``PATH``. The
  ``mkgrid`` program is an MPI program, so the ``mpi`` resource must load the
  same MPI and PnetCDF as ``compute`` does.
* To make a global mesh at a resolution that is not downloaded, those tools,
  the ``mpi`` resource, and the ``mpas`` extra on ``compute``, which checks the
  mesh once it is made. The tools' costs are in `Supported global resolutions`_.
* For plotting, network access to Natural Earth on the ``service`` resource,
  to download the map layers the plots draw.
* For meshes from prompts, the ``mpas`` and ``llm`` extras on the ``service``
  resource, where prompts are read, network access there to the model's
  provider and to Natural Earth, and the model's credentials in its
  environment, as described in `Meshes from Prompts`_. Reading a prompt also
  needs the ``compute`` resource:

  .. code-block:: console

     $ pip install "chiltepin[mpas,llm]"

Launch Arguments
----------------

Pass these arguments to ``manager.launch(MeshAgent, ...)``:

``kwargs={"work_dir": "/path/to/work"}``
   Required agent argument. Supplies a writable working-data directory on the
   system hosting the agent, where the agent writes its logs and installs tools.
   A relative path or one starting with ``~`` is made absolute on the agent.
   The ``service`` and ``compute`` resources must see this directory at the same
   absolute path. Give each agent its own ``work_dir``, since agents sharing one
   could install tools over each other.

``kwargs={"metis_version": "5.2.1"}``
   Optional agent argument. The Metis version to install for partitioning, as
   it appears in the release tag without the leading ``v``, such as ``5.2.1``.
   Defaults to ``5.2.1``. Anything else raises ``ValueError``.

``kwargs={"mpas_tools_version": "2.0.0"}``
   Optional agent argument. The MPAS-Tools tag to install for regional meshes,
   such as ``2.0.0``, written without a ``v`` prefix, since the MPAS-Tools tags
   have none. Defaults to ``2.0.0``. Anything else raises ``ValueError``.

``kwargs={"limited_area_version": "2.2"}``
   Optional agent argument. The MPAS-Limited-Area version to install for
   ``create_region`` meshes, as it appears in the release tag without the
   leading ``v``, such as ``2.2``. Defaults to ``2.2``. Anything else raises
   ``ValueError``.

``kwargs={"jigsaw_version": "ce6a88a33f518490c9f429fa5fa7df2874645f32"}``
   Optional agent argument. The JIGSAW revision to install, a branch, a tag or
   a commit given in full, from ``github.com/NOAA-GSL/jigsaw``, GSL's fork of
   ``github.com/dengwirda/jigsaw``. The fork stores JIGSAW's marks in
   ``signed char``, without which JIGSAW runs until it is killed where plain
   ``char`` is unsigned, as on ARM. JIGSAW has no recent release to name, so
   this defaults to the fork's commit that was tested.
   Anything that is not a plain branch, tag or commit name raises
   ``ValueError``.
``kwargs={"mkgrid_version": "feature/nesting"}``
   Optional agent argument. The revision of the ``mpas_jigsaw`` fork,
   ``github.com/christopherwharrop-noaa/mpas_jigsaw``, to build ``mkgrid``
   from, as a branch, tag or commit given in full. The fork has bug fixes the
   original ``mkgrid`` lacks. It defaults to the branch ``feature/nesting``
   until the fork has a tag, so the commit it resolves to when it is installed
   is recorded. Anything but a plain branch, tag or commit name raises
   ``ValueError``.
``kwargs={"mesh_tools_version": "4967f0fbb278584c11b3057c3eb4396d199f030b"}``
   Optional agent argument. The revision of ``github.com/mgduda/mesh_tools``,
   which ``sphtri_subdiv`` is built from, as a branch, tag or commit given in
   full. The repository has no tags, so this defaults to the commit that was
   tested. Anything but a plain branch, tag or commit name raises
   ``ValueError``. A name of any of these three is limited to 200 characters, with
   each ``/`` counting as three.
``kwargs={"mkgrid_ranks": 4}``
   Optional agent argument. The number of MPI ranks ``mkgrid`` runs on, on the
   ``mpi`` resource, when a global mesh is made. Defaults to 4. It is a launch
   argument and not part of a request, since it describes the site and not the
   mesh. Anything but a positive integer raises ``ValueError``.
``kwargs={"mkgrid_ranks_per_node": 4}``
   Optional agent argument. The number of those ranks on each node, which sets
   how many nodes ``mkgrid`` uses. By default all of them are on one node.
   Anything but a positive integer, or one more than ``mkgrid_ranks``, raises
   ``ValueError``.
``kwargs={"nominatim_contact": "you@example.org"}``
   Optional agent argument. The email address of whoever runs the agent, sent
   to OpenStreetMap's Nominatim service with each request when a prompt names
   a place Natural Earth lacks, such as a city or county, as Nominatim's usage
   policy asks. Without it, such places are not looked up and the prompt fails
   naming them. Anything but an email address raises ``ValueError``.

``executor``
   Resource in the launching workflow on which to deploy the agent.

``agent_workflow_config``
   Configuration dictionary defining the resources the agent will use to run
   its tasks. Must define a ``service`` resource having internet access, a
   ``compute`` resource if meshes will be partitioned, regional, made with
   JIGSAW or read from prompts, and an ``mpi`` resource if global meshes will
   be made, as described below.

``agent_workflow_include``
   Optional resource-label list restricting which configured resources are
   loaded. If supplied, it must include ``"service"``, ``"compute"`` if
   meshes will be partitioned, regional, made with JIGSAW or read from
   prompts, and ``"mpi"`` if global meshes will be made.

``agent_workflow_run_dir``
   Optional directory for the agent's workflow runtime files. Use a unique
   directory for each agent; if omitted, a unique directory is generated.

Agent Configuration
-------------------

The agent workflow configuration must contain these resources:

``service``
   Runs agent tasks that require internet access, such as downloading meshes,
   Metis, MPAS-Tools, MPAS-Limited-Area, and the map layers plots draw, and
   reading prompts with an LLM. It must have write access to the mesh output
   directory and to ``work_dir``. The agent and this resource must share these
   directories at the same absolute paths.

``compute``
   Runs tasks that do not need the internet, such as building Metis and
   MPAS-Tools, running ``project_hexes``, ``grid_rotate`` and ``create_region``,
   partitioning meshes, and plotting them. ``create_region`` and plotting need
   the ``mpas`` extra. It needs ``cmake``, ``make`` and a C compiler to build
   Metis, and ``make``, a Fortran compiler and netCDF-C and netCDF-Fortran to
   build and run the MPAS-Tools programs. It must have write access to
   ``work_dir`` and the mesh output directory at the same absolute paths as the
   agent. Requests that only download global meshes without partitioning do
   not use it. It also runs ``sphtri_subdiv`` and JIGSAW, which make a global
   mesh, and checks the mesh once it is made, which needs the ``mpas`` extra.
``mpi``
   Runs ``mkgrid`` on the ranks the ``mkgrid_ranks`` and
   ``mkgrid_ranks_per_node`` launch arguments give, when a global mesh is made.
   It is a resource with ``mpi: True`` in its configuration, which launches the
   program with the ``mpi_launcher`` it defines. Parsl runs MPI programs only
   under a batch scheduler such as Slurm or PBS, so this resource cannot use the
   ``localhost`` provider, which fails with "mpi_mode does not support
   scheduler". The other resources can. It must load the same MPI and
   PnetCDF as ``compute``, which built ``mkgrid``, and see ``work_dir`` and the
   mesh output directory at the same absolute paths as the agent. Requests that
   do not make a global mesh do not use it.

For local execution:

.. code-block:: python

   agent_config = {
       "service": {"provider": "localhost"},
       "compute": {"provider": "localhost"},
   }

A local configuration like this one has no ``mpi`` resource, so it can download
global meshes and make regional ones, but cannot make a global mesh at a
resolution that is not downloaded.

The ``environment`` setting of a resource lists the commands that run before its
tasks, which is where to load modules. For regional meshes, the ``compute``
resource must provide ``nf-config`` and ``nc-config``. For example, with
spack-stack modules:

.. code-block:: python

   "compute": {
       "provider": "localhost",
       "environment": [
           "source /usr/lmod/lmod/init/bash",
           "module use /opt/spack-stack/envs/unified-env/modules/Core",
           "module load stack-gcc",
           "module load stack-openmpi",
           "module load netcdf-fortran",
           "module load cmake",
       ],
   },

Actions
-------

``download_global_mesh(resolution, mesh_data_dir)``
   Downloads the requested global mesh. Returns a dictionary with ``"static"``
   (the static NetCDF file) and ``"graph"`` (the graph file). A download that
   fails in a way that may not last, a connection that fails or times out, or
   an HTTP 408, 429 or 5xx answer, is tried again, twice, after 30 and then 60
   seconds.

   * ``resolution``: The horizontal resolution of the global mesh to download
   * ``mesh_data_dir``: Where the agent will write the mesh files

``generate_mesh(mesh_config, mesh_data_dir, overwrite=False)``
   Generates the requested mesh in a subdirectory of ``mesh_data_dir`` named
   after the mesh. Returns the paths of the mesh's files: ``"graph"``, named
   ``<name>.graph.info``, and its mesh file, which is one of two kinds. A
   static file, ``"static"``, named ``<name>.static.nc``, has the static fields
   MPAS interpolates from geographic data, such as terrain and land use. A
   grid file, ``"grid"``, named ``<name>.grid.nc``, has the mesh only. A
   downloaded mesh, and a ``create_region`` cut of one, is a static file, since
   UCAR's meshes have the fields. A mesh the agent makes, with ``project_hexes``,
   JIGSAW or ``create_region`` from a mesh it made, is a grid file. A cut of a
   made mesh that has a static file beside its grid file, named like the made
   mesh's ``<name>.static.nc``, is cut from the static file, and is a static
   file. That is decided when the cut is made: a cut made as a grid file stays
   one when a static file is made later, unless ``overwrite=True`` cuts it
   again. A reused mesh whose directory has both files returns both. For a
   global mesh the mesh file is a symlink to the shared one, which is the made
   mesh's grid file, and for a regional mesh it is the file the programs wrote.
   The result also has ``"cells"``, the mesh's number of cells, read from the
   first line of its graph file, unless the file cannot be read.

   * ``mesh_config``: Dictionary with optional ``resolution`` (default
     ``"120km"``), mesh ``name`` (default ``"mesh_<resolution>"``),
     ``ranks``, a list or set of positive MPI rank counts to partition the
     mesh for, at most 16 distinct ones above 1, ``regional``, ``plot``, and
     for a variable-resolution global mesh, or a ``create_region`` cut of
     one, ``refinements``, ``transition_profile`` and ``transition_scale``, as
     in `Refinement regions`_ and `Cuts of refined meshes`_. A count of 1
     needs no partition. A name can be at most 200 bytes long, which is 200
     characters unless it has non-ASCII characters, must not contain control characters such as a newline, and
     must not be that of a downloaded global mesh file, such as
     ``x1.2562.graph.info``, or ``made``, the directory of the made global
     meshes. ``plot`` is ``True`` or ``False``, by default
     ``False``. Any other key raises ``ValueError``, so a misspelled key is
     not silently ignored. Or a dictionary with a ``prompt``, which describes
     the mesh instead, as in `Meshes from Prompts`_.
   * ``mesh_data_dir``: Output directory shared by the agent and its tasks.

   Without ``regional``, the request is for a global mesh. At one of the 16
   supported global resolutions listed below it is downloaded, and at any other
   it is made with JIGSAW, as described under `Supported global resolutions`_.
   A made mesh's result also has ``"generated"``, how it was made: the
   ``requested_resolution_km``, the ``division`` of the icosahedron's edges, the
   ``nominal_spacing_km`` of the mesh, its ``cells`` and the ``expected_cells``
   the division gives, and the ``tools``, the commit each tool was built from. The
   two counts differ only if JIGSAW changed the points it started from, which is
   logged as a warning, and the quality report then warns too. It has ``"quality"`` too, the report of
   ``check_mesh_quality``. Warnings, such as a quasi-uniform mesh that does not
   have exactly 12 pentagons, are only reported. A mesh whose report has errors
   is not kept, and the request raises ``RuntimeError`` naming them. A reused
   made mesh's result has both too.

   A made global mesh is kept in ``mesh_data_dir/made/x1.<cells>.<key>/``, as
   ``x1.<cells>.grid.nc`` and ``x1.<cells>.graph.info`` with its record and
   its quality report, ``x1.<cells>.quality.json``. ``<key>`` is a hash of its
   division and the tool versions, so meshes that other versions make are kept
   apart. Like a downloaded mesh, it is shared: the named mesh's files are links
   to it, and every global request and ``create_region`` cut at its resolution
   in that ``mesh_data_dir`` uses it, so it is made once. It is made in a
   ``.x1.<cells>.<key>.new-<id>`` directory beside it and renamed into place
   once complete, so requests of one agent that need it at the same time wait
   for one to make it, and a request that finds it made by another agent first
   uses that one. A request that fails leaves nothing there, but an agent that
   is killed while it makes one can leave a ``.x1.<cells>.<key>.new-<id>``
   directory, which nothing removes. Something in its place that is not a
   finished made mesh raises ``RuntimeError`` naming it, to be removed so the
   mesh is made again. Removing or replacing a named mesh leaves the made mesh
   alone. A named mesh's ``generated`` has its own ``requested_resolution_km``,
   and a cut's ``source`` has that of the request that made the global mesh.

   With ``regional``, a regional mesh is generated. ``regional`` must be a
   dictionary with exactly one key, ``project_hexes`` or ``create_region``,
   which chooses how. All the numbers in either block must be real numbers, not
   strings, and finite.

   ``project_hexes`` generates a new rectangular mesh. Its ``resolution`` can
   be any positive number of kilometers written as digits followed by ``km``,
   such as ``"2km"`` or ``"7.5km"``. No limit is placed on the size of the
   mesh, so a fine resolution over a large extent can ask for a very large
   mesh. Its value is a dictionary with these numbers:

   * ``center_lat``: Latitude of the center, from -90 to 90 degrees.
   * ``center_lon``: Longitude of the center, from -180 to 360 degrees.
   * ``extent_x_km`` and ``extent_y_km``: Width and height of the region in
     kilometers, each greater than 0.
   * ``rotation_degrees``: Optional. Counter-clockwise rotation of the mesh
     about its center. If it is not 0, ``grid_rotate`` is run.

   For example:

   .. code-block:: python

      {
          "resolution": "15km",
          "name": "conus",
          "regional": {
              "project_hexes": {
                  "center_lat": 39.0,
                  "center_lon": -98.0,
                  "extent_x_km": 5000,
                  "extent_y_km": 3000,
              }
          },
      }

   The mesh holds the cells of the region and also 7 layers of cells around
   it, which limited-area MPAS uses for its boundary, so it extends about 8
   cells beyond ``extent_x_km`` and ``extent_y_km`` on each side.

   ``project_hexes`` draws the rectangle on a Lambert conformal cone touching
   the sphere at ``center_lat``. The cone's apex is at the pole, and cells at or
   past it are misplaced, so a mesh, with its boundary layers, must not reach
   the pole: ``extent_y_km / 2`` plus 8 cells must be less than ``6371.229 /
   tan(|center_lat|)`` km. A request that reaches it raises ``ValueError``
   giving the largest ``extent_y_km`` for its center and cell size. Use
   ``create_region`` for a region around a pole. A center on the equator is
   allowed: the cone then touches 0.0001 degrees north of it, since
   ``project_hexes`` divides by the sine of the latitude it touches at. This
   moves cells by at most about 40 m on a mesh 10000 km across.

   A region that covers only a few cells can make ``project_hexes`` crash or
   write no mesh. The request then raises ``RuntimeError`` naming the log file,
   and nothing is left behind, so give a region several cells across in each
   direction.

   The mesh directory of a ``project_hexes`` mesh also keeps the inputs the
   programs read, ``namelist.projections`` and, if rotated, ``namelist.input``.
   The MPAS-Tools programs are installed first if they are not already
   installed. Each run writes its own logs, ``project_hexes.<id>.*`` and
   ``grid_rotate.<id>.*`` in ``work_dir/logs``, and a failure names both of
   its log files.

   ``create_region`` cuts a region out of the global mesh of its
   ``resolution``, which is the downloaded mesh at one of the 16 supported
   global resolutions, and the made one at any other, as a global request has
   it, so it can be any resolution a global mesh can be made at, ``0.91km`` to
   ``5120km``. A downloaded mesh goes to ``mesh_data_dir`` unless it is already
   there, and is kept for reuse. Requests that need the same global mesh in the
   same ``mesh_data_dir`` at the same time wait for one download, so none
   replaces a file another is reading. A made one is made, or found, in
   ``mesh_data_dir/made`` as above, so cuts and global requests at one
   resolution share it. A cut at a fine resolution makes the whole global mesh
   first, so a cut at ``2km`` needs a global mesh of about 147 million cells,
   which the costs under `Supported global resolutions`_ apply to. Its value is
   a dictionary
   with exactly one shape, whose value holds that shape's numbers. Sizes are in
   kilometers, latitudes from -90 to 90 degrees, and longitudes from -180 to 360
   degrees:

   * ``circle``: ``center_lat``, ``center_lon``, and ``radius_km``.
   * ``ellipse``: ``center_lat``, ``center_lon``, ``semi_major_axis_km`` and
     ``semi_minor_axis_km``, with the minor axis not longer than the major one,
     and optionally ``orientation_degrees``, the clockwise rotation of the major
     axis from due north, by default 0. Any angle can be given, and it is
     written as the same direction within one turn.
   * ``polygon``: ``vertices``, a list of at least 3 ``[lat, lon]`` pairs in
     order around the boundary, and ``inside_lat`` and ``inside_lon``, a point
     inside the region. MPAS-Limited-Area warns that a concave polygon can give
     wrong results when MPAS interpolates static fields, so keep it convex.
   * ``channel``: ``upper_lat`` and ``lower_lat``, the latitudes of a band
     around the globe, with ``upper_lat`` greater than ``lower_lat``.

   A radius or semi-axis must be greater than 0 and less than half the
   circumference of the Earth, 20015.8 km, since a larger one reaches past the
   opposite side of the globe.

   For example:

   .. code-block:: python

      {
          "resolution": "60km",
          "name": "colorado",
          "regional": {
              "create_region": {
                  "circle": {
                      "center_lat": 39.0,
                      "center_lon": -105.5,
                      "radius_km": 400,
                  }
              }
          },
      }

   The mesh holds the cells of the region and also 8 layers of cells around
   it, which limited-area MPAS uses for its boundary, so it extends about 8
   cells beyond the shape. ``create_region`` fails if it cannot find a region
   smaller than the whole globe, for example for a shape smaller than a cell, a
   polygon whose inside point is outside it or whose edges cross, a channel too
   narrow to hold a cell, or a shape that covers nearly the whole globe. The
   request then raises ``RuntimeError`` naming both log files. The program
   prints its errors to the ``.stdout`` log, not the ``.stderr`` one. The
   mesh directory also keeps ``region.pts``, the points file the program read.
   MPAS-Limited-Area is installed first if it is not already installed. Each
   run writes its own logs, ``create_region.<id>.*`` in ``work_dir/logs``.

   The result of a ``create_region`` mesh also has ``"source"``, the global mesh
   it was cut from, refined or not: its ``static`` or ``grid``, ``graph`` and ``cells``, and for a made one
   its ``generated``, its ``quality`` report, with the ``report_file`` it is in,
   and ``reused``, whether it was made before this request. The cut is not
   checked itself, so its result has no ``quality``, and ``source`` points to
   the report of the mesh it was cut from. A reused cut's result has its
   ``source`` too, without ``quality`` if that report is gone.

   If partitions are requested, the result also has ``"partitions"``, a
   dictionary mapping each rank count to its partition file in the mesh
   subdirectory. Metis is installed first if it is not already installed.

   With ``"plot": True``, images of the mesh are drawn as ``plot_mesh`` draws
   them with its defaults, once the mesh and its partitions are complete. The
   result then also has ``"plots"``, the list of their paths in the mesh
   subdirectory: ``<name>.png``, and for a refined mesh with several top-level
   regions ``<name>.1.png`` and so on. A plot that fails does not fail the
   request, which returns the mesh with ``"plot_error"`` saying why instead of
   ``"plots"``. That includes a missing ``compute`` resource, a missing ``mpas``
   extra, or a failed plotting install. A plot drawn without some map layers has
   both ``"plots"`` and ``"plot_error"``.

   Before it creates anything or downloads anything, the action checks that the
   workflow defines the resources the request needs: ``service`` for a global
   or ``create_region`` mesh, ``compute`` for a regional mesh, a made global
   mesh, or if partitions are requested, and ``mpi`` for a global mesh or a cut
   at a resolution that is made, even if the made mesh is there already, and
   for a mesh with refinements. If
   one is missing it raises ``RuntimeError`` naming it. Installing a tool that
   is missing also needs both ``service`` and ``compute``, and checks for them
   when it runs.

   A finished mesh keeps a record of the request that made it,
   ``<name>.mesh.json`` in its subdirectory, written last. A request for a
   name that exists in ``mesh_data_dir`` reuses that mesh if it matches: the
   same ``resolution`` and ``regional`` block, and for a regional mesh the
   same ``mpas_tools_version`` or ``limited_area_version`` that made it, and
   for a made global mesh, or a cut from one, the same number of divisions,
   however the resolution is written, so ``7.3km`` and ``7.30km`` are one mesh,
   and the same
   ``jigsaw_version``, ``mkgrid_version`` and ``mesh_tools_version``, which are
   compared as given, not as the commits they resolved to. The
   rank counts and ``plot`` do not count. Partitions the mesh lacks, or that
   another ``metis_version`` made, are made, a plot is drawn if the mesh has
   none, and the result also has ``"reused": True``. A request that does not
   match raises ``FileExistsError`` saying how it differs, and so does a
   directory or file of the name without a record, such as a mesh another
   request is still making, without changing it. Only a real directory is
   reused, not a link to one.

   With ``overwrite=True``, the mesh is made again, even if it matches, in a
   new ``.<name>.new-<id>`` directory beside the old one. Only once it is
   complete is whatever has the name moved aside, the new mesh moved in, and
   the old one removed, so a request that fails leaves the old mesh as it was.
   A link of the name is removed, not what it points to. A made global mesh,
   uniform or refined, is not made again, since other names share it: a global
   mesh is linked to it again, and a cut is cut from it again. To make one
   again, remove its directory in ``mesh_data_dir/made``. An agent that is
   killed while it overwrites can leave a ``.<name>.new-<id>`` directory, or a
   ``.<name>.old-<id>`` one holding the old mesh, which nothing removes.

   Optional numbers count as their defaults, so a request without
   ``rotation_degrees`` or ``orientation_degrees`` matches one with 0, and an
   ellipse's orientation counts within one turn. Other numbers must be equal:
   a longitude of -105 does not match 255, and a rotation of 360 does not
   match 0, since ``grid_rotate`` runs for it.

   If a request that makes a mesh fails, its mesh subdirectory and everything
   in it are removed so the name can be used again. A reused mesh stays as it
   was, except that a partition that fails is made again by the next request.
   Global mesh files already downloaded to ``mesh_data_dir``, and made global
   meshes in its ``made`` directory, are kept for reuse. If cleanup itself fails, for example because the request was
   interrupted while a partition was still running, the agent logs a warning
   naming the leftover directory, which must be removed before the name can be
   used again. An invalid ``mesh_config`` raises ``ValueError`` before anything
   is checked, created or downloaded.

``mesh_config_from_prompt(prompt, model, buffer_km=50.0, reasoning_effort=None)``
   Reads a prompt without making the mesh, and returns ``{"mesh_config":
   request}``, the request in the form ``generate_mesh`` takes, with
   ``"fallback"`` and ``"merged"`` as ``generate_mesh`` returns them for a
   prompt, when there are any. See `Meshes from Prompts`_.

``partition_mesh(mesh_path, num_ranks)``
   Partitions a graph file with Metis, installing Metis first if needed.
   ``mesh_path`` must be a non-empty string. A relative path or one starting
   with ``~`` is made absolute on the agent, and the returned paths are
   absolute. Partition files are written next to the graph file. ``num_ranks``
   is one integer greater than 1 or a non-empty list of at most 16 distinct
   ones; anything else raises ``ValueError``. Returns the partition file path
   for an integer, or a dictionary of ``{rank: path}`` for a list. Each call
   writes its own logs, ``partition_mesh.<rank>.<id>.stdout`` and ``.stderr``
   in ``work_dir/logs``, whose first lines show the graph file, and a failure
   names its ``.stderr`` file.

``plot_mesh(mesh_path, title=None, zoom=None, center_lat=None, center_lon=None)``
   Draws PNG images of a mesh on the ``compute`` resource, and returns the list
   of their absolute paths. A mesh gets one image, except a refined global mesh
   drawn with the default view, as described below. The image is written next
   to the mesh as ``<name>.png``, for example ``conus.png`` for
   ``conus.static.nc`` or ``conus.grid.nc``, and replaces an earlier one. Images are written under
   temporary names and renamed when all are complete, so a failed plot keeps
   earlier images. Plotting is prepared first if it is not already.
   Meshes whose names differ only by ``.static``, ``.grid`` or ``.nc``, such as
   ``a.nc``, ``a.grid.nc`` and ``a.static.nc`` in one directory, are drawn to
   the same ``a.png``, and their quality reports are the same ``a.quality.json``.

   * ``mesh_path``: Path to a mesh's static or grid file. A relative path or one
     starting with ``~`` is made absolute on the agent.
   * ``title``: Title of the image, by default ``"MPAS mesh: <name>"``.
   * ``zoom``, ``center_lat`` and ``center_lon``: The view of a global mesh, as
     described below. Giving any of them for a regional mesh raises
     ``ValueError``, without drawing.

   A mesh is regional if any of its cells is in a boundary layer, as every
   ``project_hexes`` and ``create_region`` mesh is, or if its cells cover less
   than 99.9% of the sphere, and global otherwise. A region without boundary
   layers is drawn with every cell as interior.

   * A regional mesh is drawn on a flat map shaped like the region, with its
     cells colored by boundary layer, from white for the interior to purple for
     layer 7, on a fixed scale with a color bar. Coastlines and country borders
     are drawn over it, and state and province lines too on a map less than 60
     degrees across over North America, or 30 degrees elsewhere. A region
     across the 180th meridian is drawn in one piece, and one around a pole as
     a band up to the pole. The whole region is drawn at once, which takes
     about 2.5 GB of memory on the ``compute`` resource for each million
     cells, so the largest regional meshes may not fit. A cut of a refined
     mesh also has its regions outlined, as in `Cuts of refined meshes`_.
   * A global mesh is drawn on a sphere with coastlines, seen from above
     ``center_lat`` and ``center_lon``, by default 0N 0E. ``zoom`` is greater
     than 0. The default makes the globe fill the image, and a larger zoom shows
     less of the globe, with larger cells. Above a zoom of 2, the coastlines
     come from the detailed layer.

   * A refined global mesh has each region tinted and outlined in its own
     color: the core more strongly, with a solid edge, and the transition more
     faintly, with a dashed outer edge. Its cells that are not hexagons are
     filled by shape, pentagons red and heptagons blue, and any other shape,
     such as an octagon, is also ringed so that it can be found. A legend below
     the globe names each region by its path, shape, resolution and
     transition, and counts each shape of cell present. A request's plot gives
     the resolutions as the request writes them, such as 50 km, and a plot
     drawn later with ``plot_mesh`` gives the mesh's spacings, such as 49.87
     km, to hundredths of a km. Unless ``zoom`` or the
     center is given, the mesh gets one image per top-level region, centered on
     the region and zoomed to fit it with its transition, so regions on
     opposite sides of the globe are each seen. The first is ``<name>.png`` and
     the others ``<name>.<path>.png``, such as ``conus.1.png``, with the region
     added to their titles unless a ``title`` is given. A view given draws one image, centered by default
     on the first region. A top-level band goes around the globe, so its image
     is a flat map of its latitudes and transition, its edges drawn as lines
     of latitude. Bands are outlined, not tinted, on a globe.

   On a sphere, cell edges are drawn in full where cells come out at least 10
   pixels across in the image, and fade out below, until they are gone at 2.5
   pixels, so finer cells do not blur into gray. A cell's size is measured face
   on, so its edges do not fade toward the edge of the globe, where the
   foreshortened cells crowd into a gray band. At the default zoom a 120km mesh shows its edges in full and a 60km mesh shows
   faint ones.

   If a map layer is missing, the image is drawn without it, and a warning
   naming the log is logged. Each plot writes its own logs, ``plot_mesh.<id>.*``
   in ``work_dir/logs``, and a failure raises ``RuntimeError`` naming both.
   ``FileNotFoundError`` is raised for a mesh file that does not exist.

``check_mesh_quality(mesh_path, resolution_km=None)``
   Checks a mesh file's integrity and quality on the ``compute`` resource, and
   returns a report. It needs the ``mpas`` extra there, for numpy and netCDF4.
   The report is also written next to the mesh as ``<name>.quality.json``, named
   as the image of ``plot_mesh`` is, and replaces an earlier one. It works on
   any MPAS mesh file: downloaded, ``project_hexes``, ``create_region`` or made
   by JIGSAW, global or regional, in single or double precision, on a sphere of
   any radius.

   * ``mesh_path``: Path to a mesh's static or grid file. A relative path or one
     starting with ``~`` is made absolute on the agent.
   * ``resolution_km``: The finest cell spacing that was asked for. A warning is
     raised if the mesh's nominal finest spacing differs from it by more than 1%.

   The result is a dictionary with ``passed`` (True if there are no errors),
   ``summary``, ``errors`` and ``warnings`` (lists of messages), ``measurements``,
   and ``report_file``, the path of the JSON file, which is None if it cannot be
   written. A mesh with errors or warnings does not raise. The summary, errors and
   warnings are logged.

   Errors name a broken mesh:

   * A connectivity index out of range, an edge with the same cell on both sides,
     a vertex that lists a cell twice, or ``cellsOnCell`` that disagrees with
     ``cellsOnEdge``.
   * Coordinates, lengths, areas or densities that are not finite numbers, or
     lengths, areas, densities and the nominal spacing that are not positive, or a
     ``sphere_radius`` that is not positive. A file without ``sphere_radius`` is
     warned about and taken to be on a sphere of radius 1.
   * Voronoi edges that do not bisect the line between their cell centers. The
     measure is the sine of the angle between the plane of each Voronoi edge and
     the bisector plane of its two cell centers, and above 0.01 is an error.
     ``mkgrid`` meshes reach 1e-12, and the single-precision files of other tools
     about 1e-4. Single precision rounds coordinates by about 6e-8 of the sphere's
     radius, which tilts short edges more, so the limits rise to 200 times that
     rounding over the shortest cell distance when that is above them. The finest
     meshes in single precision are judged more leniently.
   * Cell, triangle and kite areas that disagree by more than 1% or 0.1%, or a
     global mesh's cell areas that differ from the area of the sphere by more
     than 0.1%.
   * For a global mesh, cell shapes that cannot close a sphere. Euler's formula
     requires the sum over cells of ``6 - sides`` to be exactly 12.
   * A partition file next to the mesh that does not fit it: one with a different
     number of entries than the mesh has cells, rank numbers outside 0 to
     ``ranks - 1``, or something other than rank numbers.

   Warnings name red flags about quality. They do not say a mesh is unusable, and
   the user decides whether a mesh suits:

   * A quasi-uniform global mesh, whose density is constant, that does not have
     exactly 12 pentagons and no other non-hexagon.
   * More than 10% of cells that are not hexagons, or cells with fewer than 5
     sides.
   * Obtuse Delaunay triangles, which put a Voronoi vertex outside its triangle.
   * The nominal cell size changing by more than 0.05 per unit of distance. The
     advice is a few percent, and 0.03 is the usual design limit.
   * Voronoi edges of zero length, or a ratio of Voronoi edge to cell-center
     distance outside 0.1 to 2, where a regular hexagon has 0.577.
   * For a regional mesh with boundary layers, a layer from 1 to 7 with no cells,
     or a cell in a layer from 2 to 7 that does not touch the next layer toward the
     edge of the mesh.
   * A Voronoi tilt above 0.001, or an area difference above a hundredth of its
     error limit.
   * A partition with ranks that have no cells, or whose busiest rank has more
     than 1.1 times the mean number of cells. Metis keeps within 1.04 on the
     meshes tried.

   Meshes with refinement regions made with JIGSAW always have non-hexagons in
   their transition zones, which cannot be removed. Expect pentagons paired with
   heptagons there, and weigh the measurements instead of expecting none.

   The ``measurements`` hold the numbers behind the checks: ``kind`` (``global``
   or ``regional``), the cell, edge and vertex counts, the cell shape counts, the
   percent of non-hexagons and their count per 1000 cells, the pentagons that
   touch a heptagon or larger cell, each counted once, the minimum, mean and maximum edge lengths in
   km, percentiles and a histogram of the cell spacing, the ratio of Voronoi edge
   to cell-center distance, the nominal size gradient with its 99th percentile and
   the fraction of edges above 0.03, and the boundary layer counts of a regional
   mesh. For each Metis partition next to the mesh, ``<name>.graph.info.part.<ranks>``
   as ``partition_mesh`` writes it, there are the cells per rank, the busiest rank
   over the mean, the ranks with no cells, the number of edges between ranks and
   their fraction of all edges, and the number of neighbor ranks of each rank.
   Only the first ``nEdgesOnCell`` neighbors of each cell are read, since
   some tools write other values after them.

   The check holds the mesh's connectivity and coordinates in memory, about 0.5 KB
   per cell on the ``compute`` resource. The 15km UCAR mesh, with 2.6 million cells,
   took 1.4 GB and 10 seconds, so a mesh of 65 million cells, such as a global 3km
   mesh, needs about 35 GB.

   ``FileNotFoundError`` is raised for a mesh file that does not exist, and
   ``ValueError`` for an invalid argument or a file that is not an MPAS mesh.
   ``RuntimeError`` is raised if the ``compute`` resource is not defined or the
   check fails, and says if the Python of ``compute`` lacks the ``mpas`` extra.

``ensure_tools_installed(mesh_config)``
   Installs the tools that a ``generate_mesh`` request with this configuration
   needs, so installation can overlap with other work. That includes preparing
   plotting for a request with ``"plot": True``, and a failure to prepare it is
   raised here, though ``generate_mesh`` would only report it in
   ``"plot_error"``. It checks the configuration first, exactly as
   ``generate_mesh`` does, and raises ``ValueError`` if it is invalid. For a
   request with a ``prompt``, it prepares prompting, and Metis and plotting if
   the request asks for them. The tool for the prompt's regional mesh is known
   only once the prompt is read, so ``generate_mesh`` installs it.

``install_metis()``
   Downloads and builds Metis in ``work_dir``, unless a finished install is
   already there. The clone of GKlib, which Metis needs, is tried 3 times,
   waiting 30 and then 60 seconds, since a connection to GitHub can time out.
   GKlib installs its library in ``lib64`` on systems such as RHEL, where
   Metis does not look, so it is linked into ``lib`` too.
   A finished build leaves a marker file,
   ``work_dir/metis/<metis_version>/.installed``, which is also how a restarted
   agent finds an earlier installation. An install counts only if the marker
   exists and ``bin/gpmetis`` is an executable file, and this is checked on every
   call, so a damaged or removed install is rebuilt, even in a running agent.
   A build always starts from an empty ``work_dir/metis/<metis_version>``, so an
   interrupted or failed install is replaced by the next one. After a successful
   build the downloaded sources in ``work_dir/metis/build`` are removed. After a
   failed build they stay for debugging. This runs automatically when a request
   needs Metis, so calling it is optional, but it
   can be called early to have Metis ready. Requests that need Metis while it
   is being installed wait for that install. If it fails, each waiting request
   tries again in turn and reports its own error. The install logs are
   ``metis_download.*`` and ``metis_build.*`` in ``work_dir/logs``. Installing
   needs both the ``service`` and ``compute`` resources. If one is missing, the
   action raises ``RuntimeError`` naming it, before it starts any download.

``install_mpas_tools()``
   Downloads and builds the ``project_hexes`` and ``grid_rotate`` programs from
   MPAS-Tools in ``work_dir``, unless a finished install is already there. The
   tag named by ``mpas_tools_version`` is cloned on the ``service`` resource,
   tried 3 times as for GKlib, and built on the ``compute`` resource, which needs a Fortran compiler and netCDF
   as described above. The programs are installed in
   ``work_dir/mpas-tools/<mpas_tools_version>/bin``. Like ``install_metis()``,
   a finished build leaves a ``.installed`` marker, an install counts only if the
   marker and both executable programs exist, and this is checked on every
   call, so a damaged install is rebuilt. A build starts from an empty install
   directory, the sources in ``work_dir/mpas-tools/build`` are removed after a
   successful build, and requests that need the programs while they are being
   installed wait for that install. The logs are ``mpas_tools_download.*`` and
   ``mpas_tools_build.*`` in ``work_dir/logs``. If ``nf-config`` or
   ``nc-config`` is missing on the ``compute`` resource, the build stops with a
   message saying so and leaves an existing install alone. Installing needs both
   the ``service`` and ``compute`` resources, and raises ``RuntimeError`` naming
   a missing one before it starts any download. This runs automatically when a
   ``project_hexes`` request needs it, so calling it is optional.

``install_jigsaw()``, ``install_mkgrid()`` and ``install_sphtri_subdiv()``
   Download and build the tools that make global meshes in ``work_dir``, unless
   a finished install is already there. JIGSAW makes the points and triangles
   of a mesh, ``sphtri_subdiv`` divides an icosahedron into the points that start
   a quasi-uniform mesh, and ``mkgrid`` makes an MPAS mesh from them.
   ``install_mkgrid()`` also installs the ``ICOS.msh`` and ``GEOM.msh`` files of
   the fork. Each revision is fetched on the ``service`` resource, and only that
   revision is transferred, and built on the ``compute`` resource, as the
   requirements above describe. The installs are in
   ``work_dir/jigsaw/<jigsaw_version>``, ``work_dir/mkgrid/<mkgrid_version>`` and
   ``work_dir/mesh-tools/<mesh_tools_version>``, where a ``/`` in a branch name is
   written ``%2F``.
   Like ``install_metis()``, a finished build leaves a ``.installed`` marker, and
   an install counts only if the marker and its programs and files exist, which
   is checked on every call, so a damaged install is rebuilt. The marker holds
   the commit the install was built from, which differs from the version if that
   is a branch or tag. A branch is fetched once: an install of a branch is not
   compared with the repository again, so to build a newer commit of it, name
   the commit, or remove the install directory. The sources are fetched in
   ``.build`` next to the install directories, and a failed build keeps them. A build starts from an empty install directory, and its
   sources are removed after a successful build. Requests that need a tool while
   it is being installed wait for that install. If CMake, a compiler, ``mpicc``
   or PnetCDF is missing on the ``compute`` resource, the build stops with a
   message naming it and leaves an existing install alone. The logs are
   ``<tool>_download.*`` and ``<tool>_build.*`` in ``work_dir/logs``, where
   ``<tool>`` is ``jigsaw``, ``mkgrid`` or ``sphtri_subdiv``. Installing needs
   the ``service`` and ``compute`` resources, and raises ``RuntimeError`` naming a
   missing one before it starts any download.
``install_global_mesh_tools()``
   Installs JIGSAW, ``mkgrid`` and ``sphtri_subdiv`` in turn, leaving any that
   is already installed alone, and stops at the first that fails.
``install_limited_area()``
   Installs MPAS-Limited-Area, whose ``create_region`` program is a Python
   script, in ``work_dir``, unless a finished install is already there. On the
   ``service`` resource, the tag named by ``limited_area_version`` is cloned
   into ``work_dir/limited-area/<limited_area_version>/src``, tried 3 times as
   for GKlib. A check on the
   ``compute`` resource then imports numpy and netCDF4 with the Python of the
   agent's tasks and runs the program with it, and only then writes the
   ``.installed`` marker. If the ``mpas`` extra is missing, the check fails
   with a message saying to install it. Like the other installs, an install
   counts only if the marker and the program exist, and this is checked on
   every call, so a damaged install is replaced. An install made by an earlier
   chiltepin, which ran ``create_region`` in its own virtual environment in
   ``venv``, is replaced too, so stop agents of that chiltepin sharing
   ``work_dir`` before upgrading. An install starts from an empty install
   directory, and requests that need it while it is being installed wait for
   that install. The logs are ``limited_area_install.*`` and
   ``limited_area_check.*`` in ``work_dir/logs``. Installing needs both the
   ``service`` and ``compute`` resources, and raises ``RuntimeError`` naming a
   missing one before it starts. This runs automatically when a
   ``create_region`` request needs it, so calling it is optional.

``install_plotting()``
   Prepares plotting, unless it is already prepared. The Natural Earth map
   layers the plots draw, coastlines, country borders, and state and province
   lines, are downloaded to ``work_dir/plot/natural_earth`` on the ``service``
   resource, since the ``compute`` resource may have no internet access. A
   check on the ``compute`` resource then confirms that the Python of its tasks
   has the ``mpas`` extra and that every layer has its ``.shp``, ``.shx`` and
   ``.dbf`` files, and only then writes the ``work_dir/plot/.installed``
   marker, so a restarted agent reuses it. The logs are ``plot_download.*`` and
   ``plot_check.*`` in ``work_dir/logs``. If the extra is missing, the check
   fails with a message saying to install it. Requests that need plotting while
   it is being prepared wait for that install. Installing needs both the
   ``service`` and ``compute`` resources, and raises ``RuntimeError`` naming a
   missing one before it starts. This runs automatically when a plot is
   requested, so calling it is optional.

``install_prompting()``
   Prepares reading prompts, unless it is already prepared. On the ``service``
   resource, the Natural Earth countries and states or provinces are
   downloaded to ``work_dir/geo/natural_earth``, and a check confirms that the
   Python of the agent's tasks has the ``mpas`` and ``llm`` extras and that the
   boundaries are complete, and only then writes the ``work_dir/geo/.installed``
   marker. The logs are ``prompt_download.*`` and ``prompt_check.*`` in
   ``work_dir/logs``. Installing needs the ``service`` resource, and raises
   ``RuntimeError`` if it is not defined. This runs automatically when a prompt
   is read, so calling it is optional.

The download and generate actions return absolute paths and reuse mesh files
already downloaded to ``mesh_data_dir``.

Supply absolute paths appropriate to the system hosting the agent, not the
client launching it. Avoid concurrent writes to the same mesh files.

The ``partitions`` dictionary has integer keys. The agent exchange uses pickle by
default, which preserves them. If you configure the exchange to use JSON,
integer keys arrive as strings, a tuple sent as ``num_ranks`` arrives as a
list, and a set cannot be sent. Use a list of integers to be safe.

Supported global resolutions
----------------------------

A global mesh without ``regional`` can have any resolution from ``0.91km`` to
``5120km``. These 16 are downloaded from UCAR: ``480km``, ``384km``, ``240km``,
``120km``, ``60km``, ``48km``, ``30km``, ``24km``, ``15km``, ``12km``, ``10km``,
``7.5km``, ``5km``, ``4km``, ``3.75km``, and ``3km``, however they are written, so
``120.0km`` is ``120km``. Any other is made. A ``create_region`` mesh can have
any of them too, and is cut from the downloaded or made global mesh of its
resolution.

A made mesh follows Duda's "Generating meshes for MPAS-Atmosphere". Each edge of
an icosahedron is cut into ``N`` parts, with ``N`` the whole number nearest
``7680 / resolution``, which gives ``10 N^2 + 2`` cells, and
``sphtri_subdiv`` makes their points. JIGSAW meshes the sphere starting from
those points with a constant mesh size, and ``mkgrid`` makes the MPAS mesh. The
7680 is what the 16 downloaded meshes follow exactly, so ``N`` is 64 for
``120km``. The mesh's ``nominal_spacing_km`` is ``7680 / N``, which is what
``nominalMinDc`` holds, and may differ from the resolution asked for by up to
half a part, such as 7.3004km for ``7.3km``. A mesh needs at least 2 parts,
and at most 8460, since ``mkgrid`` numbers the mesh's edges with 32-bit integers,
which is where ``0.91km`` and ``5120km`` come from. Nothing else limits the size.

Starting JIGSAW from the divided icosahedron is what keeps the mesh quasi-uniform:
it has exactly 12 pentagons and no other cell that is not a hexagon, where
JIGSAW alone makes thousands of pentagon and heptagon pairs. If a mesh does not,
its quality report warns, and the mesh is kept. The mesh's
``mesh_config`` attribute and ``densityFunctionCode`` variable record how it was
made, in the form the ``mpas_jigsaw`` repository writes them. mkgrid copies the
attribute from the ``SaveConfig`` file the agent writes. If it leaves it out,
the agent writes it from that file on the ``compute`` resource, and logs a
warning, since the quality check, the plot and cuts read a refined mesh's
regions from it. The large files
the steps pass along are removed once the mesh is complete, and its directory in
``mesh_data_dir/made`` keeps ``GEOM.msh``, ``ICOS.msh``, ``MESH.jig``, JIGSAW's
own ``MESH.log``, and the logs, which are
``sphtri_subdiv.<id>.*``, ``jigsaw.<id>.*`` and ``mkgrid.<id>.*`` in
``work_dir/logs``.

The cost grows with the number of cells. These were measured on one machine with
8 ranks for ``mkgrid`` and a JIGSAW that uses one core:

========== =========== ================= ========================
Resolution Cells       JIGSAW            ``mkgrid``, all ranks
========== =========== ================= ========================
30km       655,362     92 s, 1.0 GB      22 s
15km       2,621,442   235 s, 4.1 GB     103-181 s, 11.9 GB
10km       5,898,242   381 s, 8.8 GB     221-378 s, 16.9-18 GB
========== =========== ================= ========================

JIGSAW needs about 1.5 KB of memory per cell, which makes a 5km mesh about 35 GB
and a 3km mesh about 100 GB, and ``mkgrid`` needs about 45 GB and 105 GB across
its ranks. Those two are extrapolated, not measured. Give the ``compute``
resource a node with that memory and enough walltime, and ``mpi`` enough ranks
or nodes. The mesh directory holds several GB of files while the mesh is made, 5 GB
or more at ``10km``. Nothing in the agent limits the size, so a request that asks for more
than the resources have fails when the scheduler stops the task. The same
costs apply to a ``create_region`` mesh at a resolution that is made, however
small its region, since the whole global mesh is made first. A regional mesh at
a fine resolution costs far less made with ``project_hexes``, which makes only
the region.

Refinement regions
------------------

A global request with ``refinements`` makes a variable-resolution global mesh:
finer cells in each region, the background's ``resolution`` elsewhere, and a
smooth change of size between them.

.. code-block:: python

   {
       "resolution": "120km",
       "name": "americas_europe",
       "transition_profile": "linear",
       "transition_scale": 1.0,
       "refinements": [
           {
               "resolution": "30km",
               "circle": {"center_lat": 40, "center_lon": -100, "radius_km": 1600},
           },
           {
               "resolution": "15km",
               "polygon": {
                   "vertices": [[36, -10], [44, -12], [58, -6], [62, 10],
                                [56, 28], [42, 30], [35, 15]],
               },
           },
       ],
   }

Each refinement has a ``resolution`` finer than the background's, or its
parent's, and one shape, which is its fine core: a ``circle`` (``center_lat``, ``center_lon``,
``radius_km``), an ``ellipse`` (``center_lat``, ``center_lon``,
``semi_major_axis_km``, ``semi_minor_axis_km`` and optionally
``orientation_degrees``, as for ``create_region``, whose major axis points at
that azimuth clockwise from north), or a ``polygon`` (``vertices``, at least 3
``[lat, lon]`` pairs in order around it), or a ``channel``, a band of latitude
(``upper_lat`` and ``lower_lat``, as for ``create_region``). A polygon must be
convex and within a hemisphere, and its edges are great circles. Distances are
on the sphere, so a region can cross the antimeridian or a pole.

A band goes around the globe between its latitudes, and a band reaching a pole,
as from 60N to 90N, is a cap around it. A band from pole to pole is the whole
globe, and is refused. Its transition is along the meridians, so a band is
held by a coarser band with room for the transition at each edge, except at a
pole. A band can hold any region, as a 15 km region over the contiguous US in
a 60 km band from 20N to 60N, but a band can be inside only another band, since
only a band reaching a pole could fit in another shape. Bands are large: a
30 km band over the tropics is about 260 000 cells, and a 3 km one about 26
million.

Outside its shape, the size grows back to the background's across a transition
``scale * (background - fine) * m / 0.03`` km wide, where ``m`` is 1 for the
``"linear"`` profile, the default, and 30/16 for ``"smoothstep"``, so the size
changes by at most ``0.03 / transition_scale`` per distance. A 30 km region in a
120 km mesh has a transition 3000 km wide. ``transition_scale`` is a number
greater than 0, by default 1, and a larger one widens the transitions. These
rules are those of the ``mpas_jigsaw`` repository's ``hfun.py``.

A refinement may hold ``refinements`` of its own, regions inside it at finer
resolutions, up to 5 levels in all:

.. code-block:: python

   {
       "resolution": "240km",
       "refinements": [
           {
               "resolution": "60km",
               "circle": {"center_lat": 40, "center_lon": -100, "radius_km": 3000},
               "refinements": [
                   {
                       "resolution": "30km",
                       "circle": {"center_lat": 40, "center_lon": -100,
                                  "radius_km": 1500},
                   },
               ],
           },
       ],
   }

A child's transition grows to its parent's resolution, not the background's,
so it is ``scale * (parent - child) * m / 0.03`` km wide: 1000 km for the 30 km
region above. Beyond it, the parent's size governs. A child, with its whole
transition, must be inside its parent's core, as the fork requires, so a
parent keeps a core of its own around its children. Children of one parent
must not have transitions that meet, as regions of the background must not.

Every resolution, the background's and each region's, is set to its
icosahedral spacing, ``7680 / N`` for the nearest whole ``N``, as a global
mesh's is, so a 13 km region is 12.995 km.

A request that cannot be made raises ``ValueError`` before anything is
installed, downloaded or made:

* a region not finer than its parent, or the background, or narrower than 100
  of its cells at its narrowest, as the fork requires;
* a polygon that is not convex, has its vertices out of order, or is larger
  than a hemisphere;
* two regions of one parent, or of the background, whose transitions would
  meet, or a child that, with its transition, reaches past its parent's core.
  Each boundary is checked at points a hundredth of a transition apart, but
  from 1 to 10 km: the narrower of two siblings', or the child's own. This measures many points, so it runs on the
  ``compute`` resource, not in the agent: ``generate_mesh`` checks it right
  after the resources, if there are two regions or a nested one, and
  ``ensure_tools_installed`` does not check it;
* ``transition_profile`` or ``transition_scale`` without ``refinements``, or
  ``refinements`` with ``project_hexes``, which makes only uniform meshes, or
  with a ``create_region`` cut apart from every region, as in
  `Cuts of refined meshes`_;
* more than 5 levels of refinements.

The mesh is made as a made global mesh is, with these differences:

1. JIGSAW is given the mesh size as a longitude-latitude grid. Its spacing is
   the finer of 0.1 degrees and the narrowest transition over 50, but no finer
   than half the finest cells, and with at most 1 billion points, about 1.3 km
   apart. The grid is checked against the exact size near every region, and the
   largest relative error is reported.
2. JIGSAW starts from the points of divided icosahedra: the background's
   division where the size is the background's, and each region resolution's
   division inside its cores, made only near the cores. No points start in the
   transitions, which JIGSAW makes on its own. The cores and the background
   then have almost no cells but hexagons, and most of the mesh's other cells
   are in the transitions, about 6% of theirs.
3. ``mkgrid`` makes the mesh at the finest spacing, which is its
   ``nominalMinDc``, with ``meshDensity`` of ``(finest / size)^4``.

A refined mesh is shared, as a made uniform mesh is, and kept in
``mesh_data_dir/made/refined.<key>/``, as ``refined.grid.nc`` and
``refined.graph.info`` with its record and its quality report,
``refined.quality.json``. ``<key>`` is a hash of its background's division,
its profile, scale and regions, at their spacings and in any order, the rule
of its size grid and the tool versions. A named refined mesh's files are links
to it, and every global request and ``create_region`` cut with the same
regions in that ``mesh_data_dir`` uses it, so it is made once. It is made,
found and kept as a made uniform mesh is, and ``overwrite`` links a name to it
again without making it. A request matches a named refined mesh if its
background, profile, scale and regions, and the tool versions, are the same.

Its result has ``"generated"`` as a made global mesh's has, without
``expected_cells``, and with each region's ``refinements`` entry
(``path``, ``resolution_km``, ``division``, ``shape``, ``target_km``, the
resolution its transition grows to, and ``transition_km``), the
``transition_profile`` and ``transition_scale``, the ``finest_spacing_km``,
the size grid's ``hfun`` (``spacing_deg``, ``points`` and ``max_error``), and
the number of ``start_points``. Its ``"quality"`` report has
``refinement_zones``, the cells and non-hexagons of each region's core and of
its transition, named by its path, such as ``core 0.0`` and ``transition
0.0`` for the first region inside the first, and of the ``background``, which
are reported and not graded. A region's core is its shape less its children
and their transitions. A cut's boundary layers, which the model does not run
on, are in none of these, and are counted as a zone of their own, ``boundary
layers``. The zones divide the mesh's cells. A size
gradient above ``0.03 / transition_scale``, plus 2%, warns, as does a size grid
whose error is above 1%. The mesh's ``mesh_config`` attribute holds the
refinement in the fork's YAML, and ``check_mesh_quality`` reads it from there,
so a refined mesh is measured by its zones whenever it is checked.

Cuts of refined meshes
----------------------

A ``create_region`` request with ``refinements`` cuts its region from the
refined global mesh of those regions, so the regional mesh keeps their finer
cells. It is the way to make a regional mesh with refinements, since
``project_hexes`` makes only uniform meshes. ``resolution`` is the
background's, and ``refinements``, ``transition_profile`` and
``transition_scale`` are as for a refined global mesh:

.. code-block:: python

   {
       "resolution": "120km",
       "name": "colorado_cut",
       "refinements": [
           {
               "resolution": "30km",
               "circle": {"center_lat": 39, "center_lon": -105.5, "radius_km": 1600},
           },
       ],
       "regional": {
           "create_region": {
               "circle": {"center_lat": 39, "center_lon": -105.5, "radius_km": 1200}
           }
       },
   }

The refined global mesh is made, or found, in ``mesh_data_dir/made`` as for a
global request with the same regions, so cutting several regions from it, or
asking for it by name too, makes it once. The cut can be any ``create_region``
shape, anywhere: in a core, across a transition, or past it into the
background. Its boundary layers are rows of cells, whatever their size, so
they are wider where the cut's edge is in coarse cells.

A cut that is clearly apart from every region raises ``ValueError`` before
anything is made, since the regions would be made and then cut away. It is
checked by bounds: each region's shape and the cut are each held in a circle,
or a channel in its latitudes, and the cut is refused only if every region's
circle is apart from it. Once cut, the cut is measured on the ``compute``
resource, and its result has ``"cut_regions"``, for each region's path, how
many cells its core has in the global mesh, ``core_cells``, how many are
interior cells of the cut, ``in_cut``, not counting its boundary layers, and
whether it ``holds`` the core ``"whole"``, in ``"part"``, or ``"none"`` of it.
A cut that holds no cell of any core raises ``ValueError``, and leaves the
refined global mesh in ``mesh_data_dir/made`` for other requests.

The cut is not checked itself, as other cuts are not. Its ``source`` is the
refined global mesh, with its ``generated`` and its ``quality`` report, which
has the zones. create_region keeps only the sphere's attributes, so the agent
copies the refined mesh's ``mesh_config`` attribute into the cut, and
``check_mesh_quality`` and ``plot_mesh`` read the regions from it. Its plot is
a flat map by boundary layer, as for any regional mesh, with each region
outlined in its color, the core's edge solid and the transition's dashed, the
cells that are not hexagons colored by shape, a legend below, and cell edges
that fade out with each cell's own size, as on a sphere. If the refined global
mesh has no ``mesh_config``, the cut has none either, so its plot draws no
regions and its quality report has no zones. The result then has
``"cut_warning"``, which says so, and still has ``cut_regions``. A reused cut
has its ``cut_regions``, and any ``cut_warning``, from its record.

Whether the transitions' share of non-hexagons, a little higher than when JIGSAW
makes the whole mesh, affects MPAS forecasts has not been measured. It is
tracked in an issue of the chiltepin repository.

Meshes from Prompts
-------------------

``generate_mesh`` makes the mesh a prompt describes, such as "a 3 km CONUS
mesh" or "a 60 km limited area ellipse over Europe without Russia", when its
``mesh_config`` has a ``prompt`` and the ``model`` that reads it:

.. code-block:: python

   result = await mesh.generate_mesh(
       {
           "prompt": "A 15 km mesh of Japan",
           "model": "bedrock/us.anthropic.claude-sonnet-5-5",
           "ranks": [4, 36],
           "plot": True,
       },
       mesh_data_dir,
   )
   result["mesh_config"]  # The request the prompt became

The prompt gives the resolution, the region, any refinements and the name,
so ``resolution``, ``regional``, ``refinements``, ``transition_profile`` and
``transition_scale`` are refused with a prompt. A ``name`` replaces the name the
model gives, ``ranks`` and ``plot`` are as for any
request, and ``buffer_km`` and ``reasoning_effort`` are as for
``mesh_config_from_prompt``. Any other key raises ``ValueError``. The result
is what ``generate_mesh`` returns for the request the prompt became, with that
request as ``"mesh_config"``, which makes the same mesh again without the
prompt. ``mesh_config_from_prompt`` only reads a prompt, and returns that
request as ``"mesh_config"``, with any ``"fallback"`` and ``"merged"``, without
making the mesh. Pass ``result["mesh_config"]`` to ``generate_mesh`` to make
it.

An existing mesh is reused, or with ``overwrite`` replaced, as for the request
the prompt became. The model reads the prompt again each time, so if it reads
it a little differently, such as a circle a few kilometers larger, the request
no longer matches the mesh it made before, and raises ``FileExistsError``.

A prompt is read with an LLM on the ``service`` resource. Reading one also
needs the ``compute`` resource, where a request's refinements are checked and
nearly every mesh a prompt asks for is made, so both are checked before the
model is asked:

1. The model answers in fixed fields: the resolution, a name, the places the
   mesh covers and those it leaves out, and, if the prompt names them, a shape
   and a method, a channel's latitudes, and refinements, as `Prompts with
   refinements`_ describes. The model never writes a mesh
   request, so its answer can only name places and choices, which are checked.
   Answers written in different ways, such as ``"15 km"`` or ``"limited area"``,
   are normalized, and an answer that cannot be is sent back to the model with
   the reason, up to three times.
2. The method follows from what the prompt names, at any resolution the
   tools can make. A prompt naming no places asks for a global mesh, which is
   downloaded or made. A regional mesh is made with ``project_hexes`` as a
   rectangle, unless the prompt names ``create_region``, or a shape only it
   cuts: a circle, ellipse, polygon or channel. Then it is cut from the global
   mesh of its resolution, downloaded or made. A method or shape the model
   gives that the prompt does not name does not count, except a channel, which
   needs no word for it, as for "the tropics". If the region cannot be made as
   the first of these, such as a rectangle that ``project_hexes`` cannot draw
   around a pole, or a shape the region does not fit or that is too small for
   its cells, it is made the first other way that works: a ``project_hexes``
   rectangle, or a ``create_region`` polygon, circle, ellipse or rectangle.
   What the prompt names stays as it is, except that a polygon it names can be
   made as a rectangle, which is one. So a region ``project_hexes`` cannot make
   is cut with ``create_region``, unless the prompt names ``project_hexes``,
   and then it is refused. A region cut because ``project_hexes`` cannot make
   it has ``"fallback"`` in its result, ``{"from": "project_hexes rectangle",
   "to": "create_region <shape>", "reason": ...}``, with why the rectangle
   could not be made, and its ``source`` says how many cells the global mesh
   it was cut from has. A prompt names a method or
   shape by its words, such as "limited area", "circles" or "polygonal", but
   not by the names of its places, so "Round Rock" names no circle.
3. The places are looked up in Natural Earth's detailed countries,
   continents, and states or provinces. A continent stands for its countries,
   and "Europe" leaves Russia out unless Russia is named too. Natural Earth
   puts all of Russia in Europe, so "Asia" leaves it out as well, and a prompt
   names it for its Asian part. "Contiguous United States", "CONUS" and "Lower
   48" stand for the United States without Alaska and Hawaii. A country can
   leave out states, and a country named with some of its own states only says
   which states they are. A name used for states in several countries, such as
   "Florida", or for a country and a state, such as "Georgia", stands for the
   one in the country the prompt's other places are in, as "Florida" next to
   "Uruguay" does for Uruguay's department. Otherwise a US state's name means
   the US state, so "Florida" and "Georgia" alone are the US states. A prompt
   names the others with their country, as "Florida, Uruguay" or "Punjab,
   India", or as a country, as "Georgia (country)" or "the country of Georgia".
   If the places cannot be found, the model is told why and asked once more. A
   place Natural Earth lacks is looked up with Nominatim, only if
   ``nominatim_contact`` is given. Answers are kept in
   ``work_dir/geo/nominatim``, so each place is asked for once, and requests
   from every process sharing that directory are at least a second apart, where
   its filesystem supports locks. Parts of a place more than 1000 km from the
   rest of it, as Hawaii is, are left out, while a chain of islands, as the
   Ryukyus are, stays.
4. The region is fitted to the shape in the frame its tool draws it in, with a
   margin of ``buffer_km`` and at least a tenth of the region's diameter, so
   the shape holds the whole region. The boundary layers both tools add are
   outside the shape. A shape must reach at least two cells from its center,
   since the tools cannot make a mesh of one about a cell across, so a small
   region needs small cells.

A prompt that asks for a mesh that cannot be made raises ``ValueError`` saying
why, such as a place that is not found, a circle it names made with
``project_hexes``, a region around a pole it names ``project_hexes`` for, a
global mesh or channel that leaves out places, or a region too small for its
cells as every shape it could be made as. When several ways were tried, the
message gives each one's reason. It names other ways the prompt could ask for
only if they could work. A model that cannot be reached, or gives no valid
answer, raises ``RuntimeError``. A request made from a prompt is then checked
as any other is.

``model`` is a litellm model string, such as
``"bedrock/us.anthropic.claude-sonnet-5-5"`` for Amazon Bedrock or
``"ollama_chat/gpt-oss:20b"`` for Ollama. Models that cannot be made to answer
in the fields, as some Bedrock models cannot, are asked to instead.
``reasoning_effort``, passed to litellm, sets how much the model reasons before
answering: ``"none"`` turns reasoning off for Ollama's Gemma 4
models, and ``"low"`` keeps it short for GPT-OSS. Without a GPU, reasoning can
take minutes, while ``gemma4:e4b`` with reasoning off usually answers in under a
minute on 8 CPUs.

Prompts with refinements
~~~~~~~~~~~~~~~~~~~~~~~~

A prompt can ask for finer cells over places, as `Refinement regions`_ and
`Cuts of refined meshes`_ make them: "a global mesh with 15 km over the
contiguous US and 3 km over Colorado", "3 km over Colorado and 3 km over
Japan", or "a 15 km limited area mesh of the contiguous US with 3 km over
Colorado". The model answers with a flat list of refinements, each with its
resolution, its places and those it leaves out, a shape if the prompt names
one, and ``inside``, the number of the refinement it is inside, or null. A
flat list is easier for small models to write than nested ones. Each is
turned into a refinement of the request:

- A band of latitude, such as "30 km over the tropics" or "60 km north of
  60N", is a ``channel`` refinement, whose latitudes the model gives from the
  prompt, and is used as given. A band the prompt gives no latitudes for, as
  "a coarser band around it", is fitted around the refinements inside it, and
  one with neither is refused. A band can hold other refinements, and can be
  inside only another band, or a band limited area.
- A refinement's shape is a convex polygon around its places unless the
  prompt names a circle, an ellipse or a rectangle for it. The polygon is
  their convex hull with its margin, simplified outward to at most 24
  vertices, so it covers little more than the places. A polygon must be
  within a hemisphere, so places too wide for one, such as North America
  with Greenland and the Aleutians, are an ellipse, or else a circle. A shape
  the prompt names for a global mesh is its refinements'.
- A refinement is fitted to its places and to each of its children grown by
  the child's transition, so every child and its transition are inside the
  parent's core.
- A resolution the prompt leaves out is 4 times its coarsest child's, or 3
  times if its region is under 100 of those cells across, and it is finer
  than the resolution around it, if the prompt gives that. If neither works,
  the prompt is refused, asking for the resolution. A global mesh's
  background is 4 times its coarsest top-level refinement's. All are at the
  icosahedral divisions, so "3 km over Colorado in a global mesh" has a 12 km
  background. A mesh without refinements or a resolution is 60 km.
- A limited area mesh with refinements is cut with ``create_region`` from a
  refined global mesh. The limited area is a refinement too, at the prompt's
  resolution, or one inferred as for the others, holding them, and is cut
  along its shape, chosen as a refinement's is. Its core reaches 9 of its cells past the cut, so
  the 8 rows of boundary layers ``create_region`` adds outside the cut have the
  limited area's cells. The global mesh's resolution is the one the prompt
  gives it, as in "cut from a 120 km mesh", or else 4 times the limited
  area's.

Small models sometimes put an answer's parts in the wrong fields, so these
are read as meant:

- A refinement ``inside`` itself is inside no other.
- "Global", "the world" or "Earth" named as a place stands for the whole
  globe, so it names no place.
- A prompt that asks for a global mesh, with "global", "globe" or
  "worldwide", and names no method or global mesh to cut from, is global even
  if the answer names the mesh's places. Those places are its outermost
  refinement, at the answer's resolution, holding the others, unless that
  resolution is no coarser than theirs, when they are left out.
- A global mesh's refinement whose only places are the whole globe is the
  mesh itself, as for "a global 240 km mesh with 30 km over the tropics"
  answered with the band inside a refinement over the world. So is one whose
  places are every continent, for a prompt that names no continent and no
  land, as the same prompt was also answered. It is left out, the refinements
  inside it are inside what held it, and its resolution is the mesh's if the
  answer gives none. A prompt that asks for every continent, or land, keeps
  the refinement over them.
- A global mesh's resolution no coarser than its top-level refinements' is
  left out, so the background is inferred.

A prompt with refinements that cannot be made raises ``ValueError`` saying
why: refinements with ``project_hexes``, which makes only uniform meshes; a
refinement, or a limited area with refinements, that is a latitude band; a
global mesh that leaves out places, or names a method; a refinement with
neither a resolution nor refinements inside it; a resolution coarser than the
5120 km a global mesh can be made at; a refinement no finer than the one
around it; places that fit no shape; a limited area that, with its
refinements' transitions, reaches past a hemisphere, which is better made as
a global mesh with those refinements; or refinements nested more than 5
levels, or 4 in a limited area, which is a level itself. A refinement too
narrow for 100 of the cells the prompt gives it is refused by the check of
every request.

The regions of a prompt's request must also be apart by their transitions,
or inside the region holding them. This is checked on the ``compute``
resource. Sibling refinements of one resolution that are too close, as for
"3 km over Texas and 3 km over Oklahoma", are merged into one refinement over
all their places, or for bands, one band from the lowest of their latitudes to
the highest, holding all their refinements, and the request is made again
from that, until no siblings are too close. The merged region's shape is the
one they share, if the prompt names it for each, or else chosen as for any
refinement. ``generate_mesh``'s result, and ``mesh_config_from_prompt``'s, then
has ``"merged"``, a list of
``{"places": [...], "resolution": ..., "reason": ...}``, one per merge. A
band and a refinement over places are not merged, nor are refinements of a
request written without a prompt, which names its shapes.

An answer whose refinements break the rules of nesting, with a band inside a
refinement that is not a band, or refinements nested too deep, is told to
the model as soon as it is read, with the rule, and the model is asked once
more, for refinements that follow it with the places and resolutions the
prompt asks for. If its new answer cannot be made either, the prompt is
refused with both reasons.

Regions that still cannot be made together, as siblings of different
resolutions, or a place the model did not put inside the one holding it, are
told to the model, which is asked once more, since it can fix the second, and
to keep its place names. Its answer's siblings are merged again. If its
answer still cannot be made, makes a global mesh of a limited area or the
other way around, or no longer refines a place the first answer refined at
that place's resolution or finer, the prompt is refused with the reason. The
places are compared as they are looked up, so a place written another way, as
"CONUS" for "Contiguous United States", is the same place. Messages name a
prompt's regions by their places, as "the refinement over Colorado".

Credentials
~~~~~~~~~~~

The model's provider reads its credentials from the environment of the
``service`` resource, such as ``AWS_BEARER_TOKEN_BEDROCK`` and
``AWS_REGION_NAME`` for a Bedrock API key, ``OPENAI_API_KEY``, or
``OLLAMA_API_BASE``. They are never arguments of an action, which would send
them with the request, and are removed from error messages.

Do not write a credential into a resource's ``environment`` setting, which
Parsl writes into the scripts it runs, in the workflow's run directory. Keep it
in a file only you can read on the ``service`` resource's system, and have the
setting read it:

.. code-block:: console

   $ mkdir -p ~/.config/chiltepin && chmod 700 ~/.config/chiltepin
   $ cat > ~/.config/chiltepin/bedrock.env
   export AWS_BEARER_TOKEN_BEDROCK="..."
   export AWS_REGION_NAME="us-east-1"
   $ chmod 600 ~/.config/chiltepin/bedrock.env

.. code-block:: python

   "service": {
       "provider": "localhost",
       "environment": ["source ~/.config/chiltepin/bedrock.env"],
   },

Credentials that the provider reads from files, such as AWS access keys in
``~/.aws/credentials``, need no setting. Prefer short-lived credentials, with
only the permissions the model needs.

Deployment Example
------------------

This example launches the agent and its tasks locally:

.. code-block:: python

   import asyncio
   from pathlib import Path

   from chiltepin import AgentRuntime, Workflow
   from chiltepin.agents.mpas import MeshAgent

   async def main():
       work_dir = str(Path.home() / "mpas-work")
       mesh_data_dir = str(Path.home() / "mpas-meshes")
       controller_config = {"agent-executor": {"provider": "localhost"}}
       agent_config = {
           "service": {"provider": "localhost"},
           "compute": {"provider": "localhost"},
       }

       workflow = Workflow(controller_config, run_dir="mesh-controller-runinfo")
       with workflow:
           runtime = AgentRuntime(workflow)
           async with await runtime.manager() as manager:
               mesh = await manager.launch(
                   MeshAgent,
                   executor="agent-executor",
                   kwargs={"work_dir": work_dir},
                   agent_workflow_config=agent_config,
                   agent_workflow_run_dir="mesh-agent-runinfo",
               )
               files = await mesh.download_global_mesh("480km", mesh_data_dir)
               print(files["static"])
               print(files["graph"])
               named = await mesh.generate_mesh(
                   {"resolution": "480km", "name": "forecast", "ranks": [4]},
                   mesh_data_dir,
               )
               print(named["static"])
               print(named["graph"])
               print(named["partitions"][4])

   asyncio.run(main())
