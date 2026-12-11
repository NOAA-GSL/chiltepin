# SPDX-License-Identifier: Apache-2.0
"""Real static fields, initial and boundary conditions, by launched agents.

Runs only with ``--config=<platform config>`` and ``CHILTEPIN_TEST_GEOG`` set to
the directory of the GEOG data, which is downloaded into it if it is not there.
The download is 2.3 GB and unpacks to 30 GB, so the test is skipped without it.
The config's ``service`` resource needs internet access, as for the MPAS build
and mesh tools, ``compute`` the MPAS build's tools, and ``mpi`` MPI and
PnetCDF.

This lives in its own module because Parsl allows only one loaded configuration
at a time.
"""

import json
import os
from pathlib import Path

import pytest
from netCDF4 import Dataset

from chiltepin.experiment import Experiment

GEOG = os.environ.get("CHILTEPIN_TEST_GEOG")

pytestmark = pytest.mark.skipif(
    not GEOG, reason="CHILTEPIN_TEST_GEOG does not name a GEOG data directory"
)

# A region of about 1000 cells at 50km
REGION = {
    "resolution": "50km",
    "name": "statictest",
    "forecast_ranks": 4,
    "regional": {
        "project_hexes": {
            "center_lat": 40.0,
            "center_lon": -105.0,
            "extent_x_km": 1000,
            "extent_y_km": 800,
        }
    },
}
OPTIONAL = {
    "data_sources": {
        "config_landuse_data": "MODIFIED_IGBP_MODIS_NOAH_15s",
        "config_soilcat_data": "BNU",
    },
    "preproc_stages": {"config_native_gwd_gsl_static": True},
}


@pytest.mark.asyncio
async def test_real_static_fields(
    mesh_test_directory, launch_mesh_agent, launch_model_agent
):
    experiment = Experiment(mesh_test_directory / "experiment")
    async with launch_mesh_agent("mesh") as mesher:
        mesh = await mesher.generate_mesh(REGION, str(mesh_test_directory / "meshes"))
    grid = Path(mesh["grid"])
    request = {
        "mesh": str(grid),
        "mpas_dir": str(experiment.tools / "mpas"),
        "geog_dir": GEOG,
        "run_dir": str(experiment.step("2024060112", "static")),
    }
    static = grid.with_name("statictest.static.nc")
    ugwp = grid.with_name("statictest.ugwp_oro_data.nc")
    run = Path(request["run_dir"])
    async with launch_model_agent("model", with_mpi=True) as model:
        # An option in the wrong group fails in init_atmosphere's namelist
        # read, and leaves nothing behind
        with pytest.raises(RuntimeError, match="namelist record"):
            await model.make_static(
                {**request, "namelist": {"preproc_stages": {"config_noahmp_static": 1}}}
            )
        assert not static.exists() and not run.exists()
        assert sorted(p.name for p in grid.parent.iterdir() if p.name[0] == ".") == []

        made = await model.make_static(request)
        again = await model.make_static(request)
        # Other options than the record's need overwrite
        with pytest.raises(FileExistsError, match="overwrite"):
            await model.make_static({**request, "namelist": OPTIONAL})
        optional = await model.make_static(
            {**request, "namelist": OPTIONAL}, overwrite=True
        )
    assert made["reused"] is False and again["reused"] is True
    assert made == {
        "static": str(static),
        "grid": str(grid),
        "run_dir": str(run),
        "record": str(static.with_suffix(".json")),
        "reused": False,
    }
    assert {**again, "reused": False} == made
    assert optional["reused"] is False
    assert optional["ugwp_oro_data"] == str(ugwp)
    record = json.loads(static.with_suffix(".json").read_text())
    assert record["namelist"]["data_sources"] == {
        "config_geog_data_path": f"{Path(GEOG)}/",
        **OPTIONAL["data_sources"],
    }
    assert record["mpas_version"] == "8.4.2"
    assert (run / "static.json").is_file()
    assert (run / "log.init_atmosphere.0000.out").is_file()
    # The files are written under temporary names, which are all renamed
    assert sorted(p.name for p in grid.parent.iterdir() if p.name[0] == ".") == []
    with Dataset(grid) as source, Dataset(static) as result:
        assert result.dimensions["nCells"].size == source.dimensions["nCells"].size
        assert set(source.variables) <= set(result.variables)
        for name in ("ter", "landmask", "ivgtyp", "isltyp", "albedo12m", "soilcl1"):
            assert name in result.variables
        # Land and water are both in a region on the continent's edge
        assert 0 < result["landmask"][:].mean() <= 1
        assert result["ter"][:].max() > 1000
        assert result.data_model == "NETCDF3_64BIT_DATA"
    with Dataset(ugwp) as gwd:
        assert "oa1ls" in gwd.variables


@pytest.mark.asyncio
async def test_real_initial_and_boundary_conditions(
    mesh_test_directory,
    launch_mesh_agent,
    launch_input_data_agent,
    launch_wps_agent,
    launch_model_agent,
):
    """Make a GFS run's conditions on the mesh, from its input data, and forecasts."""
    experiment = Experiment(mesh_test_directory / "experiment")
    cycle = "2024060112"
    async with launch_input_data_agent("data") as data:
        staged = await data.fetch_input_data(
            {
                "yyyymmddhh": cycle,
                "ics_or_lbcs": "both",
                "forecast_length": 6,
                "lbc_interval_hours": 6,
                "grid": "1p00",
                "stores": ["aws"],
                "output_path": str(experiment.root),
            }
        )
    assert staged["complete"] is True
    ungrib = experiment.step(cycle, "ungrib")
    async with launch_wps_agent("wps") as wps:
        await wps.run_ungrib(
            {
                "input_data": str(experiment.input_data(cycle)),
                "run_dir": str(ungrib),
                "wps_dir": str(experiment.tools / "wps"),
            }
        )
    async with launch_mesh_agent("mesh-again") as mesher:
        mesh = await mesher.generate_mesh(REGION, str(mesh_test_directory / "meshes"))
    mpas_dir = str(experiment.tools / "mpas")
    ics_dir = experiment.step(cycle, "make_ics")
    lbcs_dir = experiment.step(cycle, "make_lbcs")
    async with launch_model_agent("conditions", with_mpi=True) as model:
        # The static fields are those the first test made, or are made now
        static = await model.make_static(
            {
                "mesh": mesh["grid"],
                "mpas_dir": mpas_dir,
                "geog_dir": GEOG,
                "run_dir": str(experiment.step(cycle, "static")),
                "namelist": OPTIONAL,
            }
        )
        ics_request = {
            "static": static["static"],
            "ungrib": str(ungrib / "ungrib.json"),
            "mpas_dir": mpas_dir,
            "run_dir": str(ics_dir),
            "ranks": 4,
        }
        lbcs_request = {
            "ics": str(ics_dir),
            "ungrib": str(ungrib / "ungrib.json"),
            "mpas_dir": mpas_dir,
            "run_dir": str(lbcs_dir),
            "ranks": 4,
        }
        # Too few first-guess levels fail in init_atmosphere, with the end of its log
        with pytest.raises(RuntimeError, match="config_nfglevels"):
            await model.make_ics(
                {
                    **ics_request,
                    "run_dir": str(experiment.step(cycle, "make_ics-bad")),
                    "namelist": {"dimensions": {"config_nfglevels": 5}},
                }
            )
        assert not experiment.step(cycle, "make_ics-bad").exists()
        with pytest.raises(ValueError, match="has no run of make_ics"):
            await model.make_lbcs(lbcs_request)
        ics = await model.make_ics(ics_request)
        ics_again = await model.make_ics(ics_request)
        lbcs = await model.make_lbcs(lbcs_request)
        lbcs_again = await model.make_lbcs(lbcs_request)
        forecast_request = {
            "ics": str(ics_dir),
            "lbcs": str(lbcs_dir),
            "mpas_dir": mpas_dir,
            "run_dir": str(experiment.step(cycle, "forecast")),
            "length_hours": 6,
            "history_interval_hours": 3,
            "ranks": 4,
        }
        # A time step that is not stable on the 50 km mesh is refused
        with pytest.raises(ValueError, match="is not stable"):
            await model.forecast({**forecast_request, "time_step": 600})
        forecast = await model.forecast(forecast_request)
        forecast_again = await model.forecast(forecast_request)
        # The UGWP drag reads the static step's orography file and the GEOG
        # data's non-stationary table
        ugwp = await model.forecast(
            {
                **forecast_request,
                "run_dir": str(experiment.step(cycle, "forecast-ugwp")),
                "geog_dir": GEOG,
                "namelist": {
                    "physics": {
                        "config_gwdo_scheme": "bl_ugwp_gwdo",
                        "config_ngw_scheme": True,
                    }
                },
            }
        )
    assert ics["reused"] is False and ics_again["reused"] is True
    assert lbcs["reused"] is False and lbcs_again["reused"] is True
    assert ics["init"] == str(ics_dir / "init.nc")
    assert lbcs["lbcs"] == [
        str(lbcs_dir / "lbc.2024-06-01_12.00.00.nc"),
        str(lbcs_dir / "lbc.2024-06-01_18.00.00.nc"),
    ]
    record = json.loads((ics_dir / "ics.json").read_text())
    assert record["start"] == "2024-06-01T12:00:00"
    assert record["namelist"]["dimensions"]["config_nvertlevels"] == 55
    assert json.loads((lbcs_dir / "lbcs.json").read_text())["lbcs"] == lbcs["lbcs"]
    # The runs are in their directories, and nothing else is beside them
    assert (
        sorted(path.name for path in ics_dir.parent.iterdir() if path.name[0] == ".")
        == []
    )
    with Dataset(ics["init"]) as init, Dataset(static["static"]) as fields:
        fields_cells = fields.dimensions["nCells"].size
        assert init.dimensions["nCells"].size == fields_cells
        assert init.dimensions["nVertLevels"].size == 55
        # The static fields are kept, and the atmosphere and soil are there
        assert set(fields.variables) <= set(init.variables)
        for name in ("theta", "rho", "qv", "u", "zgrid", "tslb", "smois", "sst"):
            assert name in init.variables
        theta = init["theta"][:]
        assert 200 < theta.min() and theta.max() < 1500
        assert 0 <= init["qv"][:].min() and init["qv"][:].max() < 0.1
        assert init.data_model == "NETCDF3_64BIT_DATA"
    for name in lbcs["lbcs"]:
        with Dataset(name) as lbc:
            assert {"lbc_theta", "lbc_u", "lbc_qv", "lbc_rho"} <= set(lbc.variables)
            assert lbc["lbc_theta"][:].min() > 200
    assert forecast["reused"] is False and forecast_again["reused"] is True
    run = experiment.step(cycle, "forecast")
    assert forecast["history"] == [
        str(run / f"history.2024-06-01_{hour}.00.00.nc") for hour in (12, 15, 18)
    ]
    assert len(forecast["diagnostics"]) == 7
    record = json.loads((run / "forecast.json").read_text())
    # The largest divisor of an hour at most 6 s per km of about 50 km
    assert record["time_step"] in (240, 300)
    for result in (forecast, ugwp):
        with Dataset(result["history"][-1]) as history:
            assert history.dimensions["nCells"].size == fields_cells
            assert 200 < history["t2m"][:].min() and history["t2m"][:].max() < 340
            assert 50000 < history["surface_pressure"][:].min()
            # MPASSIT reads the soil layers and terrain from history files
            assert {"zs", "dzs", "ter"} <= set(history.variables)
    log = (
        experiment.step(cycle, "forecast-ugwp") / "log.atmosphere.0000.out"
    ).read_text()
    assert "bl_ugwp_gwdo" in log and "ugwp_ngw_in" in log
