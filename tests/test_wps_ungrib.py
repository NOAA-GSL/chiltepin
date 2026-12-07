# SPDX-License-Identifier: Apache-2.0
"""Real ungrib runs, by a launched WPS agent, on GFS files a data agent staged.

Runs only with ``--config=<platform config>``. The config's ``service``
resource needs internet access to GitHub, for WPS's source, and to NOAA's data
on Amazon Web Services, for two 1 degree GFS files, about 90 MB. Its
``compute`` resource needs CMake 3.20 or newer, and C, C++ and Fortran
compilers CMake finds, with a Fortran compiler the agent has settings for.
"""

import json
import os
from pathlib import Path

import pytest

from chiltepin.experiment import Experiment


@pytest.mark.asyncio
async def test_real_ungrib_of_gfs(
    mesh_test_directory, launch_input_data_agent, launch_wps_agent
):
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
    assert staged["cycles"][0]["manifest"] == str(experiment.input_data(cycle))

    request = {
        "input_data": str(experiment.input_data(cycle)),
        "run_dir": str(experiment.step(cycle, "ungrib")),
        "wps_dir": str(experiment.tools / "wps"),
    }
    async with launch_wps_agent("wps") as wps:
        first = await wps.run_ungrib(request)
        again = await wps.run_ungrib(request)

    run = experiment.step(cycle, "ungrib")
    assert first["reused"] is False and again["reused"] is True
    assert first["vtable"]["name"] == "Vtable.GFS"
    assert first["wps_version"] == "4.7.0"
    assert [o["path"] for o in first["outputs"]] == [
        str(run / "FILE:2024-06-01_12"),
        str(run / "FILE:2024-06-01_18"),
    ]
    for output in first["outputs"]:
        assert Path(output["path"]).stat().st_size > 0
        fields = output["fields"]
        # Temperature on pressure levels, and the surface
        assert "TT" in fields and len(fields["TT"]) > 20
        assert "PSFC" in fields and "PMSL" in fields
    record = json.loads((run / "ungrib.json").read_text())
    assert record["outputs"] == first["outputs"]
    installed = (experiment.tools / "wps" / "4.7.0" / ".installed").read_text()
    assert installed.startswith("WPS 4.7.0\nsha256 ")
    # With the compilers CMake found, and the settings they were built with
    assert "\nfortran " in installed and "\nc " in installed
    settings = experiment.tools / "wps" / "4.7.0" / "share" / "chiltepin-cmake"
    assert (settings / "wps_compilers.cmake").is_file()
    assert os.access(first["vtable"]["source"], os.R_OK)
