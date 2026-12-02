# SPDX-License-Identifier: Apache-2.0
"""Real global meshes at resolutions that are not downloaded, through the agent.

Runs only with ``--config=<platform config>``. The config's ``service`` resource
needs internet access to GitHub, ``compute`` needs CMake, C and C++ compilers,
MPI and PnetCDF, which JIGSAW, mkgrid and sphtri_subdiv are built with, and the
chiltepin ``mpas`` extra, and ``mpi`` runs mkgrid on the same MPI and PnetCDF.
Partitioning builds Metis, which needs cmake and a C compiler on ``compute``.
Cutting builds MPAS-Limited-Area, whose ``create_region`` runs on ``compute``.

This lives in its own module because Parsl allows only one loaded configuration
at a time, and the mocked tests in ``test_mpas_mesh.py`` keep one loaded.
"""

import json
import re
from pathlib import Path

import pytest
import yaml
from netCDF4 import Dataset
from PIL import Image

# 7680 / 400 = 19.2 divisions of an icosahedron edge, so 19, with 10 * 19^2 + 2
# cells, spaced 7680 / 19 = 404.2 km
REQUEST = {"resolution": "400km", "name": "globe", "init_ranks": 4}
PARTS = 19
CELLS = 3612
SPACING = 7680 / PARTS


@pytest.mark.asyncio
async def test_real_global_mesh(mesh_test_directory, launch_mesh_agent):
    """Make a global mesh, check it, partition it, reuse it and replace it."""
    mesh_data_dir = str(mesh_test_directory / "meshes")
    work = mesh_test_directory / "work"
    async with launch_mesh_agent("first", with_mpi=True) as agent:
        # A resolution the tools cannot make is refused before any work
        with pytest.raises(ValueError, match="parts per edge"):
            await agent.generate_mesh({"resolution": "0.5km"}, mesh_data_dir)
        assert not (mesh_test_directory / "meshes").exists()

        result = await agent.generate_mesh(REQUEST, mesh_data_dir)
        mesh_dir = mesh_test_directory / "meshes" / "globe"
        made = sorted((mesh_test_directory / "meshes" / "made").iterdir())
        assert [entry.name.split(".")[:2] for entry in made] == [["x1", str(CELLS)]]
        entry = made[0]
        name = f"x1.{CELLS}"
        assert result["static"] == str(mesh_dir / "globe.static.nc")
        assert result["graph"] == str(mesh_dir / "globe.graph.info")
        # The named mesh links to the made mesh, which global meshes and cuts
        # at its resolution share
        assert Path(result["static"]).resolve() == entry / f"{name}.static.nc"
        assert Path(result["partitions"][4]).is_file()
        generated = result["generated"]
        assert (generated["division"], generated["cells"]) == (PARTS, CELLS)
        assert generated["nominal_spacing_km"] == pytest.approx(SPACING)
        assert generated["requested_resolution_km"] == 400.0
        assert all(re.fullmatch("[0-9a-f]{40}", c) for c in generated["tools"].values())

        # The mesh is a quasi-uniform one: 12 pentagons and the rest hexagons
        quality = result["quality"]
        assert quality["passed"] and quality["warnings"] == [], quality
        measurements = quality["measurements"]
        assert measurements["cells"] == CELLS
        assert measurements["cell_sides"] == {"5": 12, "6": CELLS - 12}
        assert measurements["euler_sum"] == 12
        assert quality["report_file"] == str(entry / f"{name}.quality.json")
        assert Path(quality["report_file"]).is_file()

        # What it was made from is in the file, and the large files are gone
        with Dataset(result["static"]) as mesh:
            assert mesh.dimensions["nCells"].size == CELLS
            # On the unit sphere mkgrid writes, lengths are in radians
            assert mesh.sphere_radius == 1.0
            assert float(mesh["nominalMinDc"][0]) * 6371.229 == pytest.approx(SPACING)
            config = yaml.safe_load(mesh.getncattr("mesh_config"))
            assert config["mesh"] == {"resolution": pytest.approx(SPACING)}
            assert config["chiltepin"]["division"] == PARTS
            assert config["chiltepin"]["jigsaw"] == generated["tools"]["jigsaw"]
            code = mesh["densityFunctionCode"][:].tobytes().decode()
            assert f"hfun_min = {SPACING!r}" in code
        assert sorted(path.name for path in mesh_dir.iterdir()) == [
            "globe.graph.info",
            "globe.graph.info.part.4",
            "globe.mesh.json",
            "globe.static.nc",
        ]
        assert sorted(path.name for path in entry.iterdir()) == [
            "GEOM.msh",
            "ICOS.msh",
            "MESH.jig",
            "MESH.log",
            f"{name}.graph.info",
            f"{name}.mesh.json",
            f"{name}.quality.json",
            f"{name}.static.nc",
        ]
        record = json.loads((mesh_dir / "globe.mesh.json").read_text())
        assert record["generated"] == generated

        # Every program wrote its logs, on the resources it ran on
        logs = work / "logs"
        for program in ("sphtri_subdiv", "jigsaw", "mkgrid"):
            assert len(list(logs.glob(f"{program}.*.stderr"))) == 1, program
        assert "Completed mkgrid" in next(logs.glob("mkgrid.*.stdout")).read_text()

        # The partitions are measured with the mesh
        report = await agent.check_mesh_quality(result["static"])
        partition = report["measurements"]["partitions"]["4"]
        assert partition["empty_ranks"] == 0 and 1.0 <= partition["imbalance"] < 1.1

        # A request like it finds the mesh, and makes nothing
        runs = len(list(logs.glob("jigsaw.*.stderr")))
        again = await agent.generate_mesh(REQUEST, mesh_data_dir)
        assert again["reused"] is True and again["generated"] == generated
        assert again["quality"]["passed"]
        assert len(list(logs.glob("jigsaw.*.stderr"))) == runs

    # A new agent finds it too. With overwrite, the named mesh is made again
    # from the made mesh, which is shared, so it is not made again.
    async with launch_mesh_agent("restart", with_mpi=True) as agent:
        again = await agent.generate_mesh(REQUEST, mesh_data_dir)
        assert again["reused"] is True
        replaced = await agent.generate_mesh(REQUEST, mesh_data_dir, overwrite=True)
        assert "reused" not in replaced
        assert replaced["generated"] == generated
        assert replaced["quality"]["report_file"] == quality["report_file"]
        assert Path(replaced["partitions"][4]).is_file()
    assert len(list((work / "logs").glob("jigsaw.*.stderr"))) == runs


# 7680 / 500 = 15.4 divisions, so 15, with 10 * 15^2 + 2 cells
CUT_RESOLUTION = "500km"
CUT_CELLS = 2252
# A region must reach at least two cells from its center
CIRCLE = {"center_lat": 39.0, "center_lon": -105.0, "radius_km": 2500.0}
ELLIPSE = {
    "center_lat": 39.0,
    "center_lon": -105.0,
    "semi_major_axis_km": 3000.0,
    "semi_minor_axis_km": 2000.0,
}


def cut(name, shape, block):
    return {
        "resolution": CUT_RESOLUTION,
        "name": name,
        "regional": {"create_region": {shape: dict(block)}},
    }


@pytest.mark.asyncio
async def test_real_cuts_from_a_made_global_mesh(
    mesh_test_directory, launch_mesh_agent
):
    """Cut a region at a made resolution, then share its global mesh."""
    meshes = mesh_test_directory / "meshes"
    mesh_data_dir = str(meshes)
    logs = mesh_test_directory / "work" / "logs"
    runs = len(list(logs.glob("jigsaw.*.stderr")))
    async with launch_mesh_agent("cut", with_mpi=True) as agent:
        # The cut makes the global mesh of its resolution first
        circle = await agent.generate_mesh(
            cut("circle", "circle", CIRCLE), mesh_data_dir
        )
        assert len(list(logs.glob("jigsaw.*.stderr"))) == runs + 1
        source = circle["source"]
        assert source["reused"] is False and source["cells"] == CUT_CELLS
        assert source["generated"]["cells"] == CUT_CELLS
        # The cut has no report of its own, but points to its source's
        assert "quality" not in circle
        assert source["quality"]["passed"], source["quality"]
        assert Path(source["quality"]["report_file"]).is_file()
        assert Path(source["static"]).parent.parent == meshes / "made"
        with Dataset(circle["static"]) as mesh:
            cells = mesh.dimensions["nCells"].size
        assert 0 < cells < CUT_CELLS
        record = json.loads((meshes / "circle" / "circle.mesh.json").read_text())
        assert record["source"]["static"] == source["static"]

        # A global mesh at the resolution links the same made mesh
        globe = await agent.generate_mesh(
            {"resolution": CUT_RESOLUTION, "name": "globe500"}, mesh_data_dir
        )
        assert Path(globe["static"]).resolve() == Path(source["static"])
        assert globe["generated"] == source["generated"]

        # Another cut is cut from it too, and nothing is made again
        ellipse = await agent.generate_mesh(
            cut("ellipse", "ellipse", ELLIPSE), mesh_data_dir
        )
        assert ellipse["source"]["reused"] is True
        assert ellipse["source"]["static"] == source["static"]
        assert len(list(logs.glob("jigsaw.*.stderr"))) == runs + 1

        # A reused cut still points to its source and its report
        again = await agent.generate_mesh(
            cut("circle", "circle", CIRCLE), mesh_data_dir
        )
        assert again["reused"] is True
        assert (
            again["source"]["quality"]["report_file"]
            == (source["quality"]["report_file"])
        )


# A 60 km circle 100 cells across in a 240 km globe, whose transition is
# (240 - 60) / 0.03 = 6000 km wide
REFINED = {
    "resolution": "240km",
    "name": "refined",
    "refinements": [
        {
            "resolution": "60km",
            "circle": {"center_lat": 40.0, "center_lon": -100.0, "radius_km": 3000.0},
        }
    ],
}


# A circle inside the region's core
REFINED_CUT = {
    **REFINED,
    "name": "cut",
    "plot": True,
    "regional": {
        "create_region": {
            "circle": {"center_lat": 40.0, "center_lon": -100.0, "radius_km": 1500.0}
        }
    },
}


@pytest.mark.asyncio
async def test_real_refined_mesh(mesh_test_directory, launch_mesh_agent):
    """Make a mesh with a refinement region, check it, reuse it, and cut it."""
    mesh_data_dir = str(mesh_test_directory / "meshes")
    logs = mesh_test_directory / "work" / "logs"
    async with launch_mesh_agent("refined", with_mpi=True) as agent:
        result = await agent.generate_mesh({**REFINED, "plot": True}, mesh_data_dir)
        mesh_dir = mesh_test_directory / "meshes" / "refined"
        assert result["static"] == str(mesh_dir / "refined.static.nc")
        # One image for its one region, with a legend below the globe
        assert "plot_error" not in result, result
        assert result["plots"] == [str(mesh_dir / "refined.png")]
        with Image.open(result["plots"][0]) as image:
            assert image.size[0] == 1500 and image.size[1] > 1590
        # Shared, in the made directory
        shared = Path(result["static"]).resolve()
        assert shared.parent.parent == mesh_test_directory / "meshes" / "made"
        assert shared.parent.name.startswith("refined.")
        generated = result["generated"]
        assert generated["division"] == 32 and generated["finest_spacing_km"] == 60.0
        assert generated["refinements"][0]["transition_km"] == pytest.approx(6000.0)
        assert generated["hfun"]["max_error"] < 0.01
        quality = result["quality"]
        assert quality["passed"] and quality["warnings"] == [], quality
        measurements = quality["measurements"]
        assert measurements["euler_sum"] == 12
        assert measurements["size_gradient"]["max"] <= 0.0306
        zones = measurements["refinement_zones"]
        assert set(zones) == {"core 0", "transition 0", "background"}
        # The cores and background start from the divided icosahedron, so
        # nearly all their cells are hexagons
        assert zones["core 0"]["percent"] < 1.0
        assert zones["background"]["percent"] < 1.0
        assert measurements["cells"] == generated["cells"]
        with Dataset(result["static"]) as mesh:
            config = yaml.safe_load(mesh.getncattr("mesh_config"))
            # mkgrid's nominal spacing is the finest, on the unit sphere
            assert float(mesh["nominalMinDc"][0]) * 6371.229 == pytest.approx(60.0)
        assert config["mesh"]["refinements"][0]["radius"] == 3000.0
        assert config["chiltepin"]["refinement"]["regions"][0]["division"] == 128
        runs = len(list(logs.glob("jigsaw.*.stderr")))
        again = await agent.generate_mesh(REFINED, mesh_data_dir)
        assert again["reused"] is True and again["generated"] == generated
        assert again["quality"]["report_file"] == quality["report_file"]
        assert len(list(logs.glob("jigsaw.*.stderr"))) == runs
        # A cut inside the region's core, from the same refined mesh
        cut = await agent.generate_mesh(REFINED_CUT, mesh_data_dir)
        assert len(list(logs.glob("jigsaw.*.stderr"))) == runs
        assert Path(cut["source"]["static"]) == shared
        assert cut["source"]["reused"] is True
        region = cut["cut_regions"]["0"]
        assert region["holds"] == "part" and 0 < region["in_cut"] < region["core_cells"]
        assert "plot_error" not in cut, cut
        with Dataset(cut["static"]) as mesh:
            assert mesh.dimensions["nCells"].size < generated["cells"]
            assert int(mesh["bdyMaskCell"][:].max()) > 0
            config = yaml.safe_load(mesh.getncattr("mesh_config"))
        assert config["chiltepin"]["refinement"]["regions"][0]["path"] == "0"
        # Drawn on a flat map, in one image
        assert cut["plots"] == [str(Path(cut["static"]).with_name("cut.png"))]
        assert Path(cut["plots"][0]).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


# Inside the 60 km circle, a 30 km circle 100 cells across, whose transition
# to 60 km is (60 - 30) / 0.03 = 1000 km wide, and fits: 1500 + 1000 < 3000
NESTED = {
    "resolution": "240km",
    "name": "nested",
    "refinements": [
        {
            "resolution": "60km",
            "circle": {"center_lat": 40.0, "center_lon": -100.0, "radius_km": 3000.0},
            "refinements": [
                {
                    "resolution": "30km",
                    "circle": {
                        "center_lat": 40.0,
                        "center_lon": -100.0,
                        "radius_km": 1500.0,
                    },
                }
            ],
        }
    ],
}


@pytest.mark.asyncio
async def test_real_nested_mesh(mesh_test_directory, launch_mesh_agent):
    """Make a mesh with a region inside a region, and check each zone."""
    mesh_data_dir = str(mesh_test_directory / "meshes")
    async with launch_mesh_agent("nested", with_mpi=True) as agent:
        # A child that does not fit is refused before anything is made
        misfit = json.loads(json.dumps(NESTED))
        misfit["name"] = "misfit"
        misfit["refinements"][0]["refinements"][0]["circle"]["radius_km"] = 2500.0
        with pytest.raises(ValueError, match="past the core of its parent"):
            await agent.generate_mesh(misfit, mesh_data_dir)
        assert not (mesh_test_directory / "meshes" / "misfit").exists()

        result = await agent.generate_mesh(NESTED, mesh_data_dir)
        generated = result["generated"]
        regions = [
            (r["path"], r["resolution_km"], r["target_km"])
            for r in generated["refinements"]
        ]
        assert regions == [("0", 60.0, 240.0), ("0.0", 30.0, 60.0)]
        assert generated["finest_spacing_km"] == 30.0
        quality = result["quality"]
        assert quality["passed"] and quality["warnings"] == [], quality
        measurements = quality["measurements"]
        assert measurements["euler_sum"] == 12
        assert measurements["size_gradient"]["max"] <= 0.0306
        zones = measurements["refinement_zones"]
        assert list(zones) == [
            "core 0",
            "transition 0",
            "core 0.0",
            "transition 0.0",
            "background",
        ]
        assert sum(zone["cells"] for zone in zones.values()) == measurements["cells"]
        for core in ("core 0", "core 0.0", "background"):
            assert zones[core]["percent"] < 1.0, zones
        with Dataset(result["static"]) as mesh:
            config = yaml.safe_load(mesh.getncattr("mesh_config"))
            assert float(mesh["nominalMinDc"][0]) * 6371.229 == pytest.approx(30.0)
        (outer,) = config["mesh"]["refinements"]
        assert outer["refinements"][0]["radius"] == 1500.0
