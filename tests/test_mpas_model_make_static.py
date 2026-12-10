# SPDX-License-Identifier: Apache-2.0
"""Real static fields of a mesh, made by a launched model agent.

Runs only with ``--config=<platform config>`` and ``CHILTEPIN_TEST_GEOG`` set to
the directory of the GEOG data, which is downloaded into it if it is not there.
The download is 2.3 GB and unpacks to 30 GB, so the test is skipped without it.
The config's ``service`` resource needs internet access, as for the MPAS build
and mesh tools, ``compute`` the MPAS build's tools, and ``mpi`` MPI, PnetCDF,
and the chiltepin ``mpas`` extra, which the test reads the output with.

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
        "ranks": 4,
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
        # The partition for another number of ranks is not there
        with pytest.raises(ValueError, match="partition_mesh"):
            await model.make_static({**request, "ranks": 3})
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
    assert record["ranks"] == 4 and record["mpas_version"] == "8.4.2"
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
