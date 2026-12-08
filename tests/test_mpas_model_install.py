# SPDX-License-Identifier: Apache-2.0
"""A real build of MPAS, by a launched model agent.

Runs only with ``--config=<platform config>``. The config's ``service``
resource needs internet access to GitHub, for MPAS's source and its MPAS-Data
tables. Its ``compute`` resource needs CMake, C and Fortran compilers, MPI and
PnetCDF that CMake finds, and git, python3 and internet access to GitHub, which
MPAS's CMake build uses to clone two physics repositories.
"""

import os

import pytest

from chiltepin.experiment import Experiment


@pytest.mark.asyncio
async def test_real_install_of_mpas(mesh_test_directory, launch_model_agent):
    experiment = Experiment(mesh_test_directory / "experiment")
    mpas_dir = experiment.tools / "mpas"
    async with launch_model_agent("model") as model:
        first = await model.install_mpas(str(mpas_dir))
        again = await model.install_mpas(str(mpas_dir))
    assert first == again
    prefix = mpas_dir / "8.4.2"
    assert first["prefix"] == str(prefix)
    for name, program in (
        ("init_atmosphere", "mpas_init_atmosphere"),
        ("atmosphere", "mpas_atmosphere"),
    ):
        assert first[name] == str(prefix / "bin" / program)
        assert os.access(first[name], os.X_OK)
    # The default namelists, streams and physics tables come with the install
    share = prefix / "share" / "MPAS"
    assert (share / "core_init_atmosphere" / "namelist.init_atmosphere").is_file()
    assert (share / "core_atmosphere" / "streams.atmosphere").is_file()
    assert (share / "core_atmosphere" / "RRTMG_LW_DATA").is_file()
    installed = (prefix / ".installed").read_text().splitlines()
    assert installed[0] == "MPAS 8.4.2"
    assert installed[1] == (
        "sha256 03e2d518c2f32eccbfa84a48d2c7efa223967819f4f72856f36b87c3b1a796f5"
    )
    assert installed[2].startswith("data sha256 ")
    assert installed[3].startswith("fortran ") and installed[4].startswith("c ")
    # The source and its checksums are removed, and the logs kept
    assert sorted(path.name for path in mpas_dir.iterdir()) == ["8.4.2", "logs"]
    assert (mpas_dir / "logs" / "mpas_build.stdout").is_file()
    # Its programs find the shared libraries it installed through their rpath
    assert (prefix / "lib" / "libmpas_atmosphere.so").is_file()
