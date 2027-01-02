# SPDX-License-Identifier: Apache-2.0
"""A real MPAS experiment, from a mesh to maps of UPP's files, by an experiment agent.

Runs only with ``--config=<platform config>`` and ``CHILTEPIN_TEST_GEOG``, as
``test_mpas_model_make_static.py`` does. The experiment agent runs every step
through launched mesh, input data, WPS, model, MPASSIT, UPP and plot agents.
The input data agent's ``service`` resource downloads two 1 degree GFS files
from Amazon Web Services, about 90 MB, the WPS agent builds WPS and runs
``ungrib``, and the model agent builds MPAS, makes the static fields and the
conditions, and runs the forecasts, on the ``mpi`` resource, with 2 ranks for
the initial conditions, 3 for the boundary conditions and 4 for the forecast,
which the mesh is partitioned for when it is made. The MPASSIT agent builds
MPASSIT, which needs ESMF, and interpolates each of the forecast's history
times, on 2 ranks. The UPP agent builds UPP, with the libraries the platform's
``upp_environment`` loads, and writes GRIB2 files of each time, on 2 ranks. The
plot agent downloads its map layers and draws pygraf's maps of each time.

This lives in its own module because Parsl allows only one loaded configuration
at a time.
"""

import json
import os
from pathlib import Path

import pytest
from netCDF4 import Dataset
from PIL import Image

GEOG = os.environ.get("CHILTEPIN_TEST_GEOG")

pytestmark = pytest.mark.skipif(
    not GEOG, reason="CHILTEPIN_TEST_GEOG does not name a GEOG data directory"
)

CYCLE = "2024060112"
# A region of about 1000 cells at 50km
REGION = {
    "resolution": "50km",
    "name": "colorado",
    "regional": {
        "project_hexes": {
            "center_lat": 40.0,
            "center_lon": -105.0,
            "extent_x_km": 1000,
            "extent_y_km": 800,
        }
    },
}
UGWP = {"physics": {"config_gwdo_scheme": "bl_ugwp_gwdo", "config_ngw_scheme": True}}


@pytest.mark.asyncio
async def test_real_regional_experiment(mesh_test_directory, launch_mpas_experiment):
    root = mesh_test_directory / "experiment"
    cycle = root / CYCLE
    spec = {
        "experiment": str(root),
        "cycle": CYCLE,
        "mesh": REGION,
        "input_data": {"grid": "1p00", "stores": ["aws"]},
        "geog_dir": GEOG,
        "length_hours": 6,
        "history_interval_hours": 3,
        # The Thompson microphysics UPP assumes for MPAS, and the MYNN boundary
        # layer, outside the resolutions MPAS recommends them for, to check
        # that the tools work together
        "physics_suite": "convection_permitting",
        "ics_ranks": 2,
        "lbcs_ranks": 3,
        "forecast_ranks": 4,
        "mpassit_ranks": 2,
        "upp_ranks": 2,
    }
    async with launch_mpas_experiment("experiment") as agents:
        # The manifest has each step's result, which the result leaves out,
        # and is of the latest run, so it is read after each
        first = await agents["experiment"].run_experiment(spec)
        first_steps = json.loads(Path(first["manifest"]).read_text())["steps"]
        again = await agents["experiment"].run_experiment(spec)
        again_steps = json.loads(Path(again["manifest"]).read_text())["steps"]
        # A time step that is not stable on the 50 km mesh is refused by the
        # forecast step, once the steps before it are reused
        with pytest.raises(
            RuntimeError, match="The forecast step failed: .*not stable"
        ):
            await agents["experiment"].run_experiment({**spec, "time_step": 600})
        steps = first_steps
        ics = steps["ics"]["result"]
        model = agents["model"]
        # Too few first-guess levels fail in init_atmosphere, with its error
        with pytest.raises(RuntimeError, match="config_nfglevels"):
            await model.make_ics(
                {
                    **steps["ics"]["arguments"][0],
                    "run_dir": str(cycle / "make_ics-bad"),
                    "namelist": {"dimensions": {"config_nfglevels": 5}},
                }
            )
        # The UGWP drag reads the static step's orography file, which the GSL
        # option makes, and the GEOG data's non-stationary table
        await model.make_static(
            {
                **steps["static"]["arguments"][0],
                "namelist": {"preproc_stages": {"config_native_gwd_gsl_static": True}},
            },
            overwrite=True,
        )
        ugwp = await model.forecast(
            {
                **steps["forecast"]["arguments"][0],
                "run_dir": str(cycle / "forecast-ugwp"),
                "geog_dir": GEOG,
                "physics_suite": "mesoscale_reference",
                "namelist": UGWP,
            }
        )
    mesh_dir = root / "meshes" / "colorado"
    # Every step ran, and the manifest of the last run records the failure
    assert first["state"] == "done" and again["state"] == "done"
    assert list(steps) == [
        "mesh",
        "input_data",
        "static",
        "ungrib",
        "ics",
        "lbcs",
        "forecast",
        "mpassit",
        "upp",
        "plots",
    ]
    assert first["manifest"] == str(cycle / "experiment.json")
    manifest = json.loads((cycle / "experiment.json").read_text())
    assert manifest["state"] == "failed"
    assert manifest["steps"]["forecast"]["state"] == "failed"
    assert first["log"] == str(cycle / "experiment.log")
    log = (cycle / "experiment.log").read_text()
    # Three experiments, each logged from its start to its end
    assert log.count("INFO experiment of 2024060112 started") == 3
    assert log.count("INFO experiment of 2024060112 done") == 2
    assert "ERROR experiment of 2024060112 failed" in log
    assert "INFO ungrib waiting for input_data" in log
    assert "INFO forecast done, reused" in log
    # Run again, every step reused what it had done
    for name in (
        "static",
        "ungrib",
        "ics",
        "lbcs",
        "forecast",
        "mpassit",
        "upp",
        "plots",
    ):
        assert steps[name]["result"]["reused"] is False, name
        assert again_steps[name]["result"]["reused"] is True, name
        # The result says so too
        assert again["steps"][name]["reused"] is True, name
    assert again_steps["input_data"]["result"]["downloaded"] == 0
    # The mesh, its static fields and their run, in the mesh's directory
    assert steps["mesh"]["result"]["grid"] == str(mesh_dir / "colorado.grid.nc")
    # Partitions for every step's ranks, made with the mesh
    partitions = steps["mesh"]["result"]["partitions"]
    assert sorted(partitions.values()) == [
        str(mesh_dir / f"colorado.graph.info.part.{ranks}") for ranks in (2, 3, 4)
    ]
    assert steps["lbcs"]["arguments"][0]["ranks"] == 3
    static = steps["static"]["result"]["static"]
    assert static == str(mesh_dir / "colorado.static.nc")
    assert (mesh_dir / "static" / "static.json").is_file()
    # The cycle's steps, in its directory, and nothing left beside them
    assert ics["init"] == str(cycle / "make_ics" / "init.nc")
    lbcs = steps["lbcs"]["result"]["lbcs"]
    assert lbcs == [
        str(cycle / "make_lbcs" / "lbc.2024-06-01_12.00.00.nc"),
        str(cycle / "make_lbcs" / "lbc.2024-06-01_18.00.00.nc"),
    ]
    forecast = steps["forecast"]["result"]
    run = cycle / "forecast"
    assert forecast["history"] == [
        str(run / f"history.2024-06-01_{hour}.00.00.nc") for hour in (12, 15, 18)
    ]
    assert len(forecast["diagnostics"]) == 7
    assert not (cycle / "make_ics-bad").exists()
    assert sorted(path.name for path in cycle.iterdir() if path.name[0] == ".") == []
    record = json.loads((run / "forecast.json").read_text())
    # The largest divisor of an hour at most 6 s per km of about 50 km
    assert record["time_step"] in (240, 300)
    # The suite's Thompson microphysics, with the tables made for it
    assert record["namelist"]["physics"]["config_physics_suite"] == (
        "convection_permitting"
    )
    for table in ("MP_THOMPSON_QRacrQG_DATA.DBL", "MP_THOMPSON_QIautQS_DATA.DBL"):
        assert (run / table).stat().st_size > 0
    with Dataset(ics["init"]) as init:
        cells = init.dimensions["nCells"].size
        assert init.dimensions["nVertLevels"].size == 55
        for name in ("theta", "rho", "qv", "u", "zgrid", "tslb", "smois", "sst"):
            assert name in init.variables
        theta = init["theta"][:]
        assert 200 < theta.min() and theta.max() < 1500
        assert 0 <= init["qv"][:].min() and init["qv"][:].max() < 0.1
        assert init.data_model == "NETCDF3_64BIT_DATA"
    for name in lbcs:
        with Dataset(name) as lbc:
            assert {"lbc_theta", "lbc_u", "lbc_qv", "lbc_rho"} <= set(lbc.variables)
            assert lbc["lbc_theta"][:].min() > 200
    for history in (forecast["history"][-1], ugwp["history"][-1]):
        with Dataset(history) as data:
            assert data.dimensions["nCells"].size == cells
            assert 200 < data["t2m"][:].min() and data["t2m"][:].max() < 340
            assert 50000 < data["surface_pressure"][:].min()
            # MPASSIT reads the soil layers and terrain from history files
            assert {"zs", "dzs", "ter"} <= set(data.variables)
    # MPASSIT's files, one for each history time, on the grid derived from the
    # mesh, which the mesh's interior covers, so no value is missing
    mpassit = steps["mpassit"]["result"]
    assert mpassit["run_dir"] == str(cycle / "mpassit")
    assert [output["path"] for output in mpassit["outputs"]] == [
        str(cycle / "mpassit" / f"mpassit.2024-06-01_{hour}.00.00.nc")
        for hour in (12, 15, 18)
    ]
    assert all(output["missing"] == {} for output in mpassit["outputs"])
    assert mpassit["target_grid"]["type"] == "lambert"
    # What the files lack: the aerosol-aware Thompson scheme's number
    # concentrations, and the accumulations only GSL's MPAS writes. The Thompson
    # and MYNN variables the suite writes are read.
    assert "histlist_3d" not in mpassit["dropped"]
    assert set(mpassit["dropped"]["extra"]) == {"nc", "nwfa", "nifa"}
    assert set(mpassit["dropped"]["diaglist"]) == {
        "prec_acc_c",
        "prec_acc_nc",
        "snow_acc_nc",
    }
    assert "histlist_2d" not in mpassit["dropped"]
    with Dataset(mpassit["outputs"][-1]["path"]) as data:
        grid = mpassit["target_grid"]
        assert data.dimensions["west_east_stag"].size == grid["nx"]
        assert data.dimensions["south_north_stag"].size == grid["ny"]
        # In WRF's form, for UPP: staggered winds and the base pressure
        assert data["U"].dimensions[-1] == "west_east_stag"
        assert data["V"].dimensions[-2] == "south_north_stag"
        assert {"PB", "PHB", "T2", "HGT"} <= set(data.variables)
        assert 200 < data["T2"][:].min() and data["T2"][:].max() < 340
        # The fields UPP reads that MPAS's default streams do not write
        assert {"HFX", "LH", "PBLH", "UST", "ZNT", "ISLTYP", "SWDOWN"} <= set(
            data.variables
        )
        assert {"RAINNCV", "REFL_10CM", "CANWAT", "SFROFF"} <= set(data.variables)
        assert 0 < data["PBLH"][:].max() < 6000 and data["HFX"][:].min() > -500
        assert 1 <= data["ISLTYP"][:].min() and data["ISLTYP"][:].max() <= 16
        assert 0 <= data["SWDOWN"][:].min() and data["SWDOWN"][:].max() < 1500
    # UPP's files of each time, on 2 ranks, with the Thompson control file
    upp = steps["upp"]["result"]
    assert upp["run_dir"] == str(cycle / "upp") and upp["suite"] == "thompson"
    assert [output["time"] for output in upp["outputs"]] == [
        output["time"] for output in mpassit["outputs"]
    ]
    supplied = {"GLW", "GRDFLX", "ALBSOL", "EMISS", "SEAICE", "LAI", "UDROFF"}
    for output, hours in zip(upp["outputs"], (0, 3, 6)):
        assert sorted(output["files"]) == ["POSTNAT", "POSTPRS", "POSTTWO"]
        assert output["files"]["POSTTWO"] == str(
            cycle / "upp" / f"POSTTWO.GrbF{hours:02d}"
        )
        # Every message of the control file, on the forecast's 55 levels
        assert sum(output["messages"].values()) == 1683
        # The inputs the profile supplies are read
        assert not supplied & set(output["not_found"]), output["not_found"]
    # The fields the supplied inputs make are physical, by their statistics
    stats = {}
    for line in Path(cycle / "upp" / "POSTTWO.GrbF06.stats").read_text().splitlines():
        parts = line.split(":")
        values = dict(part.split("=", 1) for part in parts if "=" in part)
        stats[(parts[3], parts[4])] = {
            key: float(values[key]) for key in ("min", "mean", "max")
        }
    for key, low, high in (
        (("DLWRF", "surface"), 100, 500),
        (("ULWRF", "surface"), 150, 700),
        (("GFLUX", "surface"), -400, 400),
        (("ICEC", "surface"), 0, 1),
        (("LAI", "surface"), 0, 10),
        (("PRATE", "surface"), 0, 0.1),
    ):
        assert key in stats, key
        assert low <= stats[key]["min"] and stats[key]["max"] <= high, (key, stats[key])
    assert stats[("USWRF", "surface")]["max"] <= stats[("DSWRF", "surface")]["max"]
    # pygraf's maps of each time, which are all drawn with the Thompson
    # microphysics and the MYNN boundary layer
    plots = steps["plots"]["result"]
    assert plots["run_dir"] == str(cycle / "plots") and plots["suite"] == "thompson"
    for output, hours in zip(plots["outputs"], (0, 3, 6)):
        assert output["forecast_hour"] == hours
        assert output["skipped"] == {}, output["skipped"]
        assert len(output["images"]) == 34
        for name, image in output["images"].items():
            assert image == str(cycle / "plots" / f"{name}_f{hours:03d}.png")
            with Image.open(image) as png:
                colors = png.convert("RGB").getcolors(maxcolors=1 << 20)
                assert png.format == "PNG" and len(colors) > 20, name
    log = Path(ugwp["run_dir"], "log.atmosphere.0000.out").read_text()
    assert "bl_ugwp_gwdo" in log and "ugwp_ngw_in" in log
