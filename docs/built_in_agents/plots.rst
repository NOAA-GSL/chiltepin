Plot Agent
==========

``chiltepin.agents.plots.PlotAgent`` draws maps of the GRIB2 files the
:doc:`upp` wrote, for people to look at. The maps are those of GSL's `pygraf
<https://github.com/NOAA-GSL/pygraf>`_, with its titles, colors, contour levels,
units and overlays, drawn with matplotlib and cartopy in the projection of the
files' grid. The agent does not use pygraf itself, whose map setup is made for
the domains of the models it plots.

For the API reference, see :doc:`../api/agents/plots`.

Requirements
------------

* Chiltepin installed in the agent and task execution environments. The tasks
  on the ``compute`` resource need the ``plots`` extra, which installs ecCodes,
  with its library, numpy, matplotlib, cartopy and shapely:

  .. code-block:: console

     $ pip install "chiltepin[plots]"

* Authentication via ``chiltepin login`` before launching the agent.
* Network access to the Academy Exchange from the agent, and from the
  ``service`` resource to Natural Earth, for the coastlines, borders and
  states the maps draw.
* UPP's run, and the directories the maps are drawn and the map layers kept
  in, at the same paths on the agent and the ``compute`` resource.

Launch Arguments
----------------

The agent takes none.

Agent Configuration
-------------------

The agent workflow configuration must contain these resources:

``service``
   Downloads the map layers, with only the standard library. It needs
   internet access to Natural Earth.
``compute``
   Draws the maps, one task for each time UPP wrote. Its tasks need the
   ``plots`` extra.

Actions
-------

``install_plotting(plot_dir)``
   Downloads the 10m Natural Earth coastlines, borders and states to
   ``plot_dir/natural_earth`` on the ``service`` resource, keeping any already
   there, and checks on the ``compute`` resource that its Python has the
   ``plots`` extra and the layers are in place, unless that is done. The logs
   are in ``plot_dir/logs``: ``plot_download.stdout`` and ``.stderr``, and
   ``plot_check.stdout`` and ``.stderr``. A failed download or check raises
   ``RuntimeError``, naming the log. ``plot_upp`` calls it when it needs it.
``plot_upp(request, overwrite=False)``
   Draws the maps of each time of UPP's run, as described in `Drawing maps`_,
   and returns the run's record, as `The record`_ describes. The result also
   has ``run_dir``, ``record``, the path of ``plots.json``, and ``reused``,
   whether an earlier run was returned in place of a new one. An invalid
   request, or UPP's files that are not there, raises ``ValueError`` before
   anything runs. A ``run_dir`` that holds something other than a run of the
   maps raises ``FileExistsError``. A missing resource, a failed install, or a
   time whose drawing fails raises ``RuntimeError``, with the end of its log,
   and so does a time none of whose maps could be drawn, with why.

Drawing maps
------------

The request has:

``upp``
   The ``run_dir`` of the :doc:`upp`'s run, whose ``upp.json`` names its files.
``plot_dir``
   The directory plotting is installed in, as for ``install_plotting``, such
   as ``<experiment>/tools/plots``.
``run_dir``
   The directory to draw the maps in, such as ``<experiment>/<cycle>/plots``.

The maps of each time are drawn at once, on the ``compute`` resource, from its
``POSTTWO`` and ``POSTPRS`` files, as ``<map>_f<hour>.png``, with the forecast
hour in three digits, such as ``temp_2m_f006.png``. They are drawn in a new
directory beside ``run_dir``, which takes its place once every time is done,
so a run that fails leaves ``run_dir`` as it was. ``run_dir/logs`` has each
time's log of the run, ``draw-<n>.stdout`` and ``.stderr``. A run that fails
keeps none, and its error has the end of the failed time's log. A run of the same UPP files,
drawn by the same maps and code, is reused, unless ``overwrite`` is true.

Maps
~~~~

The maps are pygraf's, named as pygraf names them, ``<variable>_<level>``:

* Surface: 2 m temperature and dew point, with 10 m wind barbs, 2 m relative
  humidity, 10 m wind speed, gust, sea level pressure, UPP's ``MSLMA``, with 10
  m wind barbs, the run's total precipitation, precipitable water, PBL height,
  visibility, snow depth, snow water equivalent, and the latent and sensible
  heat fluxes.
* Convection: composite and 1 km reflectivity, surface CAPE, with CIN below
  −50 J/kg hatched, most unstable CAPE, surface CIN, 0–1 and 0–3 km storm
  relative helicity, and the 2–5 km maximum updraft helicity.
* Clouds: the ceiling, above the ground, and the total, low, middle and high
  cloud cover.
* Upper air: 500 mb absolute vorticity, 250 mb wind, 850, 700 and 500 mb
  temperature, with wind barbs, 700 mb vertical velocity, each with height
  contours, and 850 mb relative humidity. Where the level is below the ground,
  it is hatched.

The units are pygraf's: °F, knots, inches, hPa, miles and thousands of feet.
Each map has pygraf's title on the left, the forecast's start, its hour and its
valid time, the field and its units in the middle, and what is drawn over the
shading on the right, and a colorbar below.

A map whose fields UPP did not write, or that more than one message of UPP's
matches, is skipped, and the record says why. A time none of whose maps could
be drawn fails, since its files are not what the maps are made for. With
the WSM6 microphysics, the control file of the :doc:`upp` has no cloud cover,
so the four cloud cover maps are skipped.

``chiltepin/agents/plots/maps.yaml`` holds the maps: each map's field, levels,
colors, units and overlays, and the GRIB2 numbers each field's message is
found by, which do not change with ecCodes' tables.

Grids
~~~~~

The maps are drawn in the projection of the files' grid, which can be any the
:doc:`mpassit` writes: Lambert conformal, polar stereographic, Mercator or
latitude-longitude. A map is 10 inches across its longer side, at 72 DPI, as
pygraf's are. Wind barbs are spaced about 35 across the shorter side of the
grid, as pygraf spaces them.

The record
~~~~~~~~~~

``run_dir/plots.json`` records what the run read and drew:

``upp`` and ``upp_md5``
   UPP's ``run_dir``, and the MD5 of its ``upp.json``.
``suite``
   The control file of UPP's run, ``thompson`` or ``wsm6``.
``drawing_md5``
   The MD5 of the maps and the code that draws them, so maps drawn by another
   version are drawn again.
``outputs``
   For each time, its ``time``, its ``forecast_hour``, the ``images`` drawn, by
   map, and the maps ``skipped``, with why.

Deployment Example
------------------

This example draws the maps of UPP's run in an experiment directory. The
:doc:`mpas_experiment` runs it as its last step, given a plot agent:

.. code-block:: python

   import asyncio
   from pathlib import Path

   from chiltepin import AgentRuntime, Workflow
   from chiltepin.agents.plots import PlotAgent


   async def main():
       experiment = Path("my-experiment").absolute()
       cycle = experiment / "2024060112"
       controller_config = {"agent-executor": {"provider": "localhost"}}
       local = {"provider": "localhost"}
       workflow = Workflow(controller_config, run_dir="controller-runinfo")
       with workflow:
           runtime = AgentRuntime(workflow)
           async with await runtime.manager() as manager:
               plots = await manager.launch(
                   PlotAgent,
                   executor="agent-executor",
                   agent_workflow_config={"service": local, "compute": local},
                   agent_workflow_run_dir="plot-agent-runinfo",
               )
               run = await plots.plot_upp(
                   {
                       "upp": str(cycle / "upp"),
                       "plot_dir": str(experiment / "tools" / "plots"),
                       "run_dir": str(cycle / "plots"),
                   }
               )
               for output in run["outputs"]:
                   print(output["time"], sorted(output["images"]), output["skipped"])


   asyncio.run(main())
