# SPDX-License-Identifier: Apache-2.0
"""A real build of MPAS, by a launched model agent.

Runs only with ``--config=<platform config>``. The config's ``service``
resource needs internet access to GitHub, for MPAS's source, its MPAS-Data
tables and two physics repositories, and git and python3, which check the
repositories out. Its ``compute`` resource needs CMake, and C and Fortran
compilers, MPI and PnetCDF that CMake finds. It needs no network, which the
test makes sure of.
"""

import os

import pytest

from chiltepin.experiment import Experiment

# As on a cluster whose compute nodes have no internet, git cannot reach any
# server from the compute resource, which is what MPAS's own checkout_externals
# would need, and fails without.
COMPUTE_OFFLINE = [
    "export GIT_CONFIG_COUNT=1",
    "export GIT_CONFIG_KEY_0=http.proxy",
    "export GIT_CONFIG_VALUE_0=http://127.0.0.1:9",
]


@pytest.mark.asyncio
async def test_real_install_of_mpas(mesh_test_directory, launch_model_agent):
    experiment = Experiment(mesh_test_directory / "experiment")
    mpas_dir = experiment.tools / "mpas"
    async with launch_model_agent(
        "model", compute_environment=COMPUTE_OFFLINE
    ) as model:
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
    # The commits of the externals, which the download checked out
    assert [line.split()[:2] for line in installed[3:5]] == [
        ["external", "physics_mmm"],
        ["external", "physics_noaa/UGWP"],
    ]
    assert all(len(line.split()[2]) == 40 for line in installed[3:5])
    assert installed[5].startswith("fortran ") and installed[6].startswith("c ")
    # The source and its checksums are removed, and the logs kept
    assert sorted(path.name for path in mpas_dir.iterdir()) == ["8.4.2", "logs"]
    assert (mpas_dir / "logs" / "mpas_build.stdout").is_file()
    # Its programs find the shared libraries it installed through their rpath
    assert (prefix / "lib" / "libmpas_atmosphere.so").is_file()
