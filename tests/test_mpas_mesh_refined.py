# SPDX-License-Identifier: Apache-2.0
"""Tests of making variable-resolution global meshes with refinement regions.

The programs are stood in, as in ``test_mpas_mesh_global_generation.py``, and
the preparation of the size grid and start points too, which
``test_mpas_refinement.py`` tests. Its task, and the quality check's zones,
are run here on small files.
"""

import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import yaml
from netCDF4 import Dataset

from chiltepin.agents.mpas import _refinement as R
from chiltepin.agents.mpas import mesh as mesh_module
from chiltepin.agents.mpas._mesh_quality import check_mesh
from chiltepin.agents.mpas.mesh import _MeshBehavior
from tests.test_mpas_mesh_global_generation import (
    COMMITS,
    TETRAHEDRON,
    Pipeline,
    define_resources,
    done_future,
    mark_tools_installed,
)
from tests.test_mpas_mesh_quality import mesh_arrays, write_mesh
from tests.test_mpas_refinement import all_points, icosahedron_file

CIRCLE = {"center_lat": 40.0, "center_lon": -100.0, "radius_km": 1600.0}
POLYGON = {
    "vertices": [[36, -10], [44, -12], [58, -6], [62, 10], [56, 28], [42, 30], [35, 15]]
}
REQUEST = {
    "resolution": "120km",
    "name": "refined",
    "refinements": [{"resolution": "30km", "circle": CIRCLE}],
}
HFUN = {"spacing_deg": 0.1348, "points": 3568456, "max_error": 0.0037}


@pytest.fixture(autouse=True)
def no_resource_check(monkeypatch):
    """Skip the resource check. Tests of the check set the resources they want."""
    monkeypatch.setattr(
        _MeshBehavior, "_configured_resources", staticmethod(lambda: None)
    )


@pytest.fixture
def behavior(tmp_path, monkeypatch):
    agent = _MeshBehavior(str(tmp_path / "work"))
    mark_tools_installed(agent)
    monkeypatch.setattr(agent, "install_global_mesh_tools", AsyncMock())
    return agent


@pytest.fixture
def pipeline(monkeypatch, behavior):
    return Pipeline(monkeypatch, behavior)


OVERLAPPING = {
    **REQUEST,
    "refinements": [
        {"resolution": "30km", "circle": CIRCLE},
        {"resolution": "15km", "polygon": POLYGON},
    ],
}


@pytest.fixture(autouse=True)
def overlaps(monkeypatch, behavior):
    """Run the overlap check here, as its task would on compute."""

    def check(refinement, **kwargs):
        result = _MeshBehavior._check_refinement_overlaps.func(behavior, refinement)
        return done_future(result)

    task = Mock(side_effect=check)
    monkeypatch.setattr(behavior, "_check_refinement_overlaps", task)
    return task


@pytest.fixture
def start(monkeypatch, behavior):
    """Stand in for the preparation of the size grid and the start points."""
    calls = []

    def prepare(mesh_dir, refinement, **kwargs):
        calls.append((mesh_dir, refinement, kwargs))
        for name in ("HFUN.msh", "INIT.msh"):
            (Path(mesh_dir) / name).write_text("data\n")
        return done_future({"hfun": dict(HFUN), "start_points": 46552})

    task = Mock(side_effect=prepare)
    monkeypatch.setattr(behavior, "_prepare_refined_start", task)
    return calls


def validate(behavior, **changes):
    behavior._validate_mesh_config({**REQUEST, **changes})


# Requests


def test_a_refined_request_is_valid(behavior):
    validate(behavior)
    validate(behavior, transition_profile="smoothstep", transition_scale=2)
    validate(
        behavior,
        refinements=[
            {"resolution": "15km", "polygon": POLYGON},
            {
                "resolution": "30km",
                "circle": {"center_lat": -30, "center_lon": 140, "radius_km": 1600},
            },
        ],
    )
    # The background can be a UCAR resolution or not, written either way
    validate(behavior, resolution="120.0km")
    validate(behavior, resolution="100km")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (
            {"refinements": None, "transition_profile": "linear"},
            "transition_profile needs refinements",
        ),
        (
            {"refinements": None, "transition_scale": 2},
            "transition_scale needs refinements",
        ),
        (
            {
                "regional": {
                    "project_hexes": {
                        "center_lat": 40,
                        "center_lon": -100,
                        "extent_x_km": 500,
                        "extent_y_km": 500,
                    }
                }
            },
            "refinements cannot be combined with project_hexes",
        ),
        ({"transition_profile": "cubic"}, "must be one of linear, smoothstep"),
        ({"transition_scale": 0}, "transition_scale must be greater than 0"),
        ({"transition_scale": "2"}, "transition_scale must be a finite number"),
        ({"refinements": []}, "must be a non-empty list"),
        ({"refinements": {"resolution": "30km"}}, "must be a non-empty list"),
        ({"refinements": ["30km"]}, r"refinements\[0\] must be a dict, got str"),
        (
            {
                "refinements": [
                    {"resolution": "30km", "circle": CIRCLE, "refinements": []}
                ]
            },
            r"refinements\[0\].refinements must be a non-empty list",
        ),
        (
            {"refinements": [{"resolution": "30km", "circle": CIRCLE, "size": 3}]},
            r"Unknown refinements\[0\] keys: size. Allowed: resolution, circle, "
            "ellipse, polygon, channel, refinements",
        ),
        ({"refinements": [{"circle": CIRCLE}]}, "is missing resolution"),
        (
            {
                "refinements": [
                    {
                        "resolution": "30km",
                        "channel": {"upper_lat": 90, "lower_lat": -90},
                    }
                ]
            },
            r"refinements\[0\].channel goes from pole to pole",
        ),
        ({"refinements": [{"resolution": "fine", "circle": CIRCLE}]}, "is not valid"),
        (
            {"refinements": [{"resolution": "30km"}]},
            r"refinements\[0\] must contain exactly one of circle, ellipse, polygon",
        ),
        (
            {
                "refinements": [
                    {"resolution": "30km", "circle": CIRCLE, "polygon": POLYGON}
                ]
            },
            "must contain exactly one of",
        ),
        (
            {"refinements": [{"resolution": "30km", "circle": {"radius_km": 9}}]},
            r"refinements\[0\].circle is missing required keys: center_lat",
        ),
        (
            {
                "refinements": [
                    {
                        "resolution": "30km",
                        "polygon": {**POLYGON, "inside_lat": 1, "inside_lon": 2},
                    }
                ]
            },
            r"Unknown refinements\[0\].polygon keys: inside_lat, inside_lon",
        ),
        (
            {
                "refinements": [
                    {
                        "resolution": "30km",
                        "polygon": {"vertices": [[0, 0], [0, 10], [3, 5], [10, 10]]},
                    }
                ]
            },
            r"refinements\[0\].polygon must be convex",
        ),
        (
            {"refinements": [{"resolution": "240km", "circle": CIRCLE}]},
            "not finer than the background",
        ),
        (
            {
                "refinements": [
                    {"resolution": "30km", "circle": {**CIRCLE, "radius_km": 900}}
                ]
            },
            "a region needs at least 100 cells",
        ),
        ({"resolution": "6000km"}, "can be made at"),
    ],
)
def test_a_refined_request_that_cannot_be_made(behavior, changes, message):
    config = {**REQUEST, **changes}
    if changes.get("refinements", "") is None:
        del config["refinements"]
    with pytest.raises(ValueError, match=message):
        behavior._validate_mesh_config(config)


def test_overlapping_regions_pass_the_agent_s_own_checks(behavior):
    """Their overlap is checked on compute, since it is costly."""
    behavior._validate_mesh_config(OVERLAPPING)


async def test_overlapping_regions_are_refused_before_anything_is_made(
    behavior, pipeline, start, overlaps, tmp_path
):
    with pytest.raises(ValueError, match="transitions of refinements"):
        await behavior.generate_mesh(OVERLAPPING, str(tmp_path / "meshes"))
    assert pipeline.calls == [] and start == []
    assert not (tmp_path / "meshes").exists()
    ((refinement,), kwargs) = overlaps.call_args
    assert refinement == behavior._refinement(OVERLAPPING)
    assert kwargs == {"executor": ["compute"]}


@pytest.mark.parametrize(
    ("future", "message"),
    [
        (done_future(error=OSError("worker lost")), "failed: worker lost"),
        (
            done_future({"error": "No module named 'numpy'", "missing": True}),
            "failed: No module named 'numpy'",
        ),
    ],
)
async def test_a_check_that_cannot_run_fails_the_request(
    monkeypatch, behavior, pipeline, tmp_path, future, message
):
    monkeypatch.setattr(
        behavior, "_check_refinement_overlaps", Mock(return_value=future)
    )
    with pytest.raises(
        RuntimeError, match=f"Checking the refinement regions {message}"
    ):
        await behavior.generate_mesh(OVERLAPPING, str(tmp_path / "meshes"))
    assert pipeline.calls == []


async def test_one_region_needs_no_overlap_task(
    behavior, pipeline, start, overlaps, tmp_path
):
    await behavior.generate_mesh(REQUEST, str(tmp_path / "meshes"))
    overlaps.assert_not_called()


def test_the_overlap_task(behavior):
    task = _MeshBehavior._check_refinement_overlaps.func
    assert task(behavior, behavior._refinement(REQUEST)) == {}
    refused = task(behavior, behavior._refinement(OVERLAPPING))
    assert (
        "transitions of refinements[0] and refinements[1] overlap" in (refused["error"])
    )
    assert "missing" not in refused


def test_the_overlap_task_says_numpy_is_missing(behavior, monkeypatch):
    monkeypatch.setitem(sys.modules, "numpy", None)
    result = _MeshBehavior._check_refinement_overlaps.func(behavior, {})
    assert result["missing"] is True and "Install chiltepin[mpas]" in result["error"]


def test_a_refined_mesh_is_not_a_shared_made_mesh(behavior):
    assert not behavior._uses_made_mesh(REQUEST)
    assert not behavior._uses_made_mesh({**REQUEST, "resolution": "100km"})


def test_the_identity_of_a_refined_mesh(behavior):
    two = [
        {"resolution": "15km", "polygon": POLYGON},
        {
            "resolution": "30km",
            "circle": {"center_lat": -30, "center_lon": 140, "radius_km": 1600},
        },
    ]
    identity = behavior._mesh_identity({**REQUEST, "refinements": two})
    assert identity["resolution"] == "120km" and identity["regional"] is None
    assert identity["division"] == 64
    assert identity["jigsaw_version"] == behavior.jigsaw_version
    assert identity["hfun_rule"] == 1
    refinement = identity["refinement"]
    assert refinement["background_km"] == 120.0 and refinement["profile"] == "linear"
    assert [r["resolution_km"] for r in refinement["regions"]] == [30.0, 15.0]
    # The order of the regions does not matter, and tuples are lists
    swapped = {
        **REQUEST,
        "refinements": [
            two[1],
            {"resolution": "15km", "polygon": {"vertices": tuple(POLYGON["vertices"])}},
        ],
    }
    assert behavior._mesh_identity(swapped) == identity


def test_how_refined_meshes_differ(behavior):
    made = behavior._mesh_identity(REQUEST)
    other = behavior._mesh_identity(
        {**REQUEST, "refinements": [{"resolution": "15km", "circle": CIRCLE}]}
    )
    assert behavior._mesh_differences(made, other) == ["its refinements differ"]
    globe = behavior._mesh_identity({"resolution": "120km"})
    assert "it is a refined global mesh, not a global mesh" in (
        behavior._mesh_differences(made, globe)
    )
    older = {**made, "hfun_rule": 0}
    assert behavior._mesh_differences(older, made) == [
        "its size grid was made by another rule"
    ]
    assert behavior._mesh_differences(made, made) == []


# Making one


async def test_a_refined_mesh_is_made_with_the_tools(
    behavior, pipeline, start, tmp_path
):
    meshes = tmp_path / "meshes"
    result = await behavior.generate_mesh(REQUEST, str(meshes))
    mesh_dir = meshes / "refined"
    entry, name = behavior._made_entry("120km", meshes, behavior._refinement(REQUEST))
    assert entry.parent == meshes / "made" and entry.name.startswith("refined.")
    assert name == "refined"
    assert pipeline.steps() == [
        "sphtri_subdiv",
        "jigsaw",
        "prepare",
        "mkgrid",
        "quality",
    ]
    # The background is divided, and the size grid and start points are
    # prepared after it, on compute, in a directory beside the shared mesh's
    build = Path(pipeline.calls[0][1])
    assert build.parent == entry.parent and build.name.startswith(f".{entry.name}.new-")
    assert pipeline.calls[0][2] == 63
    ((directory, refinement, kwargs),) = start
    assert directory == str(build) and kwargs["executor"] == ["compute"]
    assert refinement == behavior._refinement(REQUEST)
    # mkgrid's inputs are of the refinement, and its spacing is the finest
    assert pipeline.refinements == [(refinement, HFUN)]
    assert pipeline.calls[3][2] == pytest.approx(30.0 * 1000.0)
    assert pipeline.calls[4][1:] == (str(build / "refined.grid.nc"), 30.0)
    # Shared, as a made uniform mesh is: the name links to it
    assert result["grid"] == str(mesh_dir / "refined.grid.nc")
    assert Path(result["grid"]).resolve() == entry / "refined.grid.nc"
    assert Path(result["graph"]).resolve() == entry / "refined.graph.info"
    generated = result["generated"]
    assert generated["requested_resolution_km"] == 120.0
    assert generated["division"] == 64 and generated["finest_spacing_km"] == 30.0
    assert "expected_cells" not in generated
    assert generated["refinements"] == [
        {
            "path": "0",
            "resolution_km": 30.0,
            "division": 256,
            "shape": "circle",
            "target_km": 120.0,
            "transition_km": pytest.approx(3000.0),
        }
    ]
    assert generated["transition_profile"] == "linear"
    assert generated["transition_scale"] == 1.0
    assert generated["hfun"] == HFUN and generated["start_points"] == 46552
    assert result["quality"]["report_file"] == str(entry / "refined.quality.json")
    # The large files are gone
    names = sorted(path.name for path in entry.iterdir())
    assert names == [
        "GEOM.msh",
        "ICOS.msh",
        "MESH.jig",
        "refined.graph.info",
        "refined.grid.nc",
        "refined.mesh.json",
        "refined.quality.json",
    ]
    assert sorted(path.name for path in mesh_dir.iterdir()) == [
        "refined.graph.info",
        "refined.grid.nc",
        "refined.mesh.json",
    ]
    record = json.loads((mesh_dir / "refined.mesh.json").read_text())
    assert record["generated"] == generated
    assert (
        record["mesh"]["refinement"] == behavior._mesh_identity(REQUEST)["refinement"]
    )
    # The shared mesh's record is of the refined mesh alone
    shared = json.loads((entry / "refined.mesh.json").read_text())
    assert shared["mesh"] == behavior._made_mesh_identity(
        "120km", behavior._refinement(REQUEST)
    )


async def test_a_refined_mesh_needs_the_mpi_resource(
    monkeypatch, behavior, pipeline, start, tmp_path
):
    define_resources(monkeypatch, "service", "compute", "_parsl_internal")
    with pytest.raises(RuntimeError, match="'mpi'"):
        await behavior.generate_mesh(REQUEST, str(tmp_path / "meshes"))
    assert pipeline.calls == []


@pytest.mark.parametrize(
    ("future", "message"),
    [
        (done_future(error=OSError("disk full")), "failed: disk full"),
        (done_future({"error": "No module named 'numpy'"}), "failed: No module"),
    ],
)
async def test_a_failed_preparation_fails_the_request(
    monkeypatch, behavior, pipeline, tmp_path, future, message
):
    monkeypatch.setattr(behavior, "_prepare_refined_start", Mock(return_value=future))
    with pytest.raises(RuntimeError, match=f"size grid and start points {message}"):
        await behavior.generate_mesh(REQUEST, str(tmp_path / "meshes"))
    assert pipeline.steps() == ["sphtri_subdiv"]
    assert not (tmp_path / "meshes" / "refined").exists()


async def test_a_refined_mesh_is_reused_and_replaced(
    behavior, pipeline, start, tmp_path
):
    meshes = str(tmp_path / "meshes")
    first = await behavior.generate_mesh(REQUEST, meshes)
    runs = pipeline.steps().count("jigsaw")
    again = await behavior.generate_mesh(REQUEST, meshes)
    assert again["reused"] is True and pipeline.steps().count("jigsaw") == runs
    assert again["generated"] == first["generated"]
    assert again["quality"]["report_file"] == first["quality"]["report_file"]
    # Replacing the name links it to the shared mesh again, without making it,
    # as for a made uniform mesh
    replaced = await behavior.generate_mesh(REQUEST, meshes, overwrite=True)
    assert pipeline.steps().count("jigsaw") == runs
    assert replaced["generated"] == first["generated"]
    assert replaced["quality"]["report_file"] == first["quality"]["report_file"]
    assert Path(replaced["quality"]["report_file"]).is_file()
    # Another name with the same regions shares it too
    other_name = await behavior.generate_mesh({**REQUEST, "name": "twin"}, meshes)
    assert pipeline.steps().count("jigsaw") == runs
    assert Path(other_name["grid"]).resolve() == Path(first["grid"]).resolve()
    other = {**REQUEST, "refinements": [{"resolution": "15km", "circle": CIRCLE}]}
    with pytest.raises(FileExistsError, match="its refinements differ"):
        await behavior.generate_mesh(other, meshes)


async def test_a_refined_mesh_has_a_plot_per_top_level_region(
    behavior, pipeline, start, tmp_path, monkeypatch
):
    far = {"center_lat": 20.0, "center_lon": 20.0, "radius_km": 1600.0}
    request = {
        **REQUEST,
        "plot": True,
        "refinements": [
            {"resolution": "30km", "circle": CIRCLE},
            {"resolution": "30km", "circle": far},
        ],
    }
    mesh_dir = tmp_path / "meshes" / "refined"
    images = [mesh_dir / "refined.png", mesh_dir / "refined.1.png"]

    async def plot(static, **options):
        for image in images:
            image.write_bytes(b"png")
        return [str(image) for image in images], None

    draw = AsyncMock(side_effect=plot)
    monkeypatch.setattr(behavior, "_plot", draw)
    monkeypatch.setattr(behavior, "install_plotting", AsyncMock())
    result = await behavior.generate_mesh(request, str(tmp_path / "meshes"))
    assert result["plots"] == [str(image) for image in images]
    # The legend has the resolutions as the request writes them
    assert draw.call_args.kwargs == {
        "resolutions": {"background": "120km", "0": "30km", "1": "30km"}
    }
    # A reused mesh keeps its images while all are there
    again = await behavior.generate_mesh(request, str(tmp_path / "meshes"))
    assert again["reused"] is True and again["plots"] == result["plots"]
    draw.assert_awaited_once()
    images[1].unlink()
    again = await behavior.generate_mesh(request, str(tmp_path / "meshes"))
    assert again["plots"] == result["plots"] and draw.await_count == 2


# The tasks


def test_the_size_grid_and_start_points_are_prepared(tmp_path, behavior):
    icosahedron = icosahedron_file(tmp_path / "ICOS.msh")
    faces = R.icosahedron_faces(icosahedron)
    R.write_points(tmp_path / "INIT.msh", all_points(faces, 16) * R.EARTH_RADIUS_KM)
    refinement = R.refinement_of(
        480.0, [{"resolution_km": 120.0, "circle": CIRCLE}], "linear", 1.0
    )
    result = _MeshBehavior._prepare_refined_start.func(
        behavior, str(tmp_path), refinement
    )
    spacing = R.hfun_spacing_deg(refinement)
    assert result["hfun"] == {
        "spacing_deg": spacing,
        "points": R.hfun_points(spacing),
        "max_error": pytest.approx(R.hfun_error(refinement, spacing)),
    }
    points, _ = R.read_points(tmp_path / "INIT.msh")
    assert result["start_points"] == len(points)
    assert (tmp_path / "HFUN.msh").read_text().startswith("MSHID=3;ellipsoid-grid")


def test_the_preparation_says_numpy_is_missing(tmp_path, behavior, monkeypatch):
    monkeypatch.setitem(sys.modules, "numpy", None)
    result = _MeshBehavior._prepare_refined_start.func(behavior, str(tmp_path), {})
    assert (
        "Install chiltepin[mpas] in the environment of the compute resource"
        in (result["error"])
    )


def test_the_inputs_of_mkgrid_of_a_refined_mesh(tmp_path, behavior):
    (tmp_path / "MESH.msh").write_text(TETRAHEDRON)
    refinement = behavior._refinement(REQUEST)
    result = _MeshBehavior._prepare_mkgrid_inputs.func(
        behavior, str(tmp_path), 120.0, 64, 120.0, COMMITS, refinement, HFUN
    )
    assert result == {"points": 4, "triangles": 4}
    density = np.loadtxt(tmp_path / "SaveDensity")
    assert density.shape == (4,) and (density <= 1.0).all()
    config = yaml.safe_load((tmp_path / "SaveConfig").read_text())
    assert config["chiltepin"]["refinement"] == json.loads(json.dumps(refinement))
    assert config["chiltepin"]["hfun"] == HFUN
    assert config["chiltepin"]["jigsaw"] == COMMITS["jigsaw"]
    assert "refinement = " in (tmp_path / "SaveCode").read_text()
    # Without a size grid, its block is empty
    _MeshBehavior._prepare_mkgrid_inputs.func(
        behavior, str(tmp_path), 120.0, 64, 120.0, COMMITS, refinement
    )
    assert (
        yaml.safe_load((tmp_path / "SaveConfig").read_text())["chiltepin"]["hfun"] == {}
    )


# The quality report of a refined mesh


@pytest.fixture(scope="module")
def arrays():
    return mesh_arrays(levels=3)


def refined_mesh(path, arrays, config):
    write_mesh(path, arrays)
    if config is not None:
        with Dataset(path, "a") as dataset:
            dataset.setncattr("mesh_config", config)
    return path


def config_of(refinement, hfun=None):
    return R.config_text(refinement, COMMITS, HFUN if hfun is None else hfun)


def test_a_refined_mesh_is_measured_by_its_zones(tmp_path, arrays):
    refinement = R.refinement_of(
        2000.0, [{"resolution_km": 1000.0, "circle": {**CIRCLE, "radius_km": 4000.0}}]
    )
    path = refined_mesh(tmp_path / "m.nc", arrays, config_of(refinement))
    report = check_mesh(str(path))
    zones = report["measurements"]["refinement_zones"]
    assert list(zones) == ["core 0", "transition 0", "background"]
    assert (
        sum(zone["cells"] for zone in zones.values()) == report["measurements"]["cells"]
    )
    assert zones["core 0"]["cells"] > 0
    assert (
        sum(z["non_hexagons"] for z in zones.values())
        == (report["measurements"]["non_hexagons"]["count"])
    )
    assert report["measurements"]["hfun"] == HFUN
    # The refined mesh's own limit of the size gradient
    assert report["measurements"]["size_gradient"]["limit"] == pytest.approx(0.0306)


def test_a_wider_transition_has_a_lower_gradient_limit(tmp_path, arrays):
    refinement = R.refinement_of(
        2000.0,
        [{"resolution_km": 1000.0, "circle": {**CIRCLE, "radius_km": 4000.0}}],
        "linear",
        2.0,
    )
    path = refined_mesh(tmp_path / "m.nc", arrays, config_of(refinement))
    limit = check_mesh(str(path))["measurements"]["size_gradient"]["limit"]
    assert limit == pytest.approx(0.0153)


def test_a_size_grid_too_coarse_warns(tmp_path, arrays):
    refinement = R.refinement_of(
        2000.0, [{"resolution_km": 1000.0, "circle": {**CIRCLE, "radius_km": 4000.0}}]
    )
    for error, warns in ((0.02, True), (0.005, False), ("bad", False)):
        hfun = {**HFUN, "max_error": error}
        path = refined_mesh(
            tmp_path / f"m{error}.nc", arrays, config_of(refinement, hfun)
        )
        warnings = check_mesh(str(path))["warnings"]
        assert any("size grid JIGSAW read" in w for w in warnings) is warns


@pytest.mark.parametrize(
    "config",
    [
        None,
        "mesh: [unclosed",
        "just text",
        "mesh: {resolution: 120.0}\n",
        "chiltepin: {refinement: {regions: []}}\n",
        "chiltepin: {refinement: 3}\n",
    ],
)
def test_a_mesh_without_a_recorded_refinement_has_no_zones(tmp_path, arrays, config):
    path = refined_mesh(tmp_path / "m.nc", arrays, config)
    report = check_mesh(str(path))
    assert "refinement_zones" not in report["measurements"]
    assert report["measurements"]["size_gradient"]["limit"] == 0.05


def test_a_recorded_size_grid_that_is_not_a_block_is_left_out(tmp_path, arrays):
    refinement = R.refinement_of(
        2000.0, [{"resolution_km": 1000.0, "circle": {**CIRCLE, "radius_km": 4000.0}}]
    )
    config = yaml.safe_load(config_of(refinement))
    config["chiltepin"]["hfun"] = "none"
    path = refined_mesh(tmp_path / "m.nc", arrays, yaml.safe_dump(config))
    report = check_mesh(str(path))
    assert "refinement_zones" in report["measurements"]
    assert "hfun" not in report["measurements"]


# Nested refinements


INNER = {"center_lat": 39.5, "center_lon": -105.5, "radius_km": 600.0}


def nested_request(inner=INNER, levels=2):
    """Return a request of circles inside circles, ``levels`` deep."""
    outer = {"center_lat": 39.0, "center_lon": -100.0, "radius_km": 2500.0}
    resolutions = ["30km", "10km", "5km", "2.5km", "1.25km", "1km"]
    radii = [2500.0, 600.0, 300.0, 150.0, 75.0, 60.0]
    child = None
    for depth in reversed(range(levels)):
        block = dict(outer if depth == 0 else inner)
        if depth > 1:
            block["radius_km"] = radii[depth]
        node = {"resolution": resolutions[depth], "circle": block}
        if child is not None:
            node["refinements"] = [child]
        child = node
    return {"resolution": "120km", "name": "nested", "refinements": [child]}


def test_a_nested_request_is_valid(behavior):
    behavior._validate_mesh_config(nested_request())
    behavior._validate_mesh_config(nested_request(levels=5))


def test_more_than_five_levels_are_refused(behavior):
    with pytest.raises(ValueError, match="is level 6 of refinements, and there can be"):
        behavior._validate_mesh_config(nested_request(levels=6))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            {"resolution": "30km"},
            r"refinements\[0\].refinements\[0\] is 30 km, which is not finer than "
            "its parent's 30 km",
        ),
        ({"size": 1}, r"Unknown refinements\[0\].refinements\[0\] keys: size"),
        (
            {
                "circle": None,
                "polygon": {"vertices": [[0, 0], [0, 10], [3, 5], [10, 10]]},
            },
            r"refinements\[0\].refinements\[0\].polygon must be convex",
        ),
    ],
)
def test_a_nested_refinement_that_cannot_be_made(behavior, change, message):
    config = nested_request()
    child = config["refinements"][0]["refinements"][0]
    child.update(change)
    if child.get("circle", "") is None:
        del child["circle"]
    with pytest.raises(ValueError, match=message):
        behavior._validate_mesh_config(config)


async def test_a_child_that_does_not_fit_is_refused_before_anything_is_made(
    behavior, pipeline, start, overlaps, tmp_path
):
    config = nested_request(inner={**INNER, "center_lon": -125.0})
    behavior._validate_mesh_config(config)
    with pytest.raises(ValueError, match="past the core of its parent"):
        await behavior.generate_mesh(config, str(tmp_path / "meshes"))
    assert pipeline.calls == [] and start == []
    overlaps.assert_called_once()


async def test_a_nested_mesh_is_made_with_its_regions(
    behavior, pipeline, start, overlaps, tmp_path
):
    result = await behavior.generate_mesh(nested_request(), str(tmp_path / "meshes"))
    regions = result["generated"]["refinements"]
    assert [(r["path"], r["resolution_km"], r["target_km"]) for r in regions] == [
        ("0", 30.0, 120.0),
        ("0.0", 10.0, 30.0),
    ]
    assert regions[1]["transition_km"] == pytest.approx(20 / 0.03)
    assert result["generated"]["finest_spacing_km"] == 10.0
    # mkgrid makes it at the finest spacing
    assert pipeline.calls[3][2] == pytest.approx(10000.0)


def test_the_order_of_a_level_s_regions_does_not_matter(behavior):
    first = {"resolution": "10km", "circle": {**INNER, "center_lon": -108.0}}
    second = {"resolution": "10km", "circle": {**INNER, "center_lon": -94.0}}
    one = nested_request()
    one["refinements"][0]["refinements"] = [first, second]
    other = nested_request()
    other["refinements"][0]["refinements"] = [second, first]
    assert behavior._mesh_identity(one) == behavior._mesh_identity(other)
    tree = behavior._mesh_identity(one)["refinement"]["regions"]
    assert len(tree) == 1 and len(tree[0]["refinements"]) == 2
    assert behavior._mesh_identity(one) != behavior._mesh_identity(nested_request())


def test_a_nested_mesh_is_measured_by_its_zones(tmp_path, arrays):
    outer = {"resolution_km": 1000.0, "circle": {**CIRCLE, "radius_km": 6000.0}}
    outer["refinements"] = [
        {"resolution_km": 500.0, "circle": {**CIRCLE, "radius_km": 2600.0}}
    ]
    # Cells this coarse need narrow transitions to fit inside each other
    refinement = R.refinement_of(2000.0, [outer], "linear", 0.01)
    R.check_overlaps(refinement)
    path = refined_mesh(tmp_path / "m.nc", arrays, config_of(refinement))
    report = check_mesh(str(path))
    zones = report["measurements"]["refinement_zones"]
    assert list(zones) == [
        "core 0",
        "transition 0",
        "core 0.0",
        "transition 0.0",
        "background",
    ]
    assert sum(z["cells"] for z in zones.values()) == report["measurements"]["cells"]


# Cuts of refined global meshes

# A circle in the 30 km core of REQUEST's region
CUT = {
    **REQUEST,
    "name": "cut",
    "regional": {
        "create_region": {
            "circle": {"center_lat": 40.0, "center_lon": -100.0, "radius_km": 1000.0}
        }
    },
}


@pytest.fixture
def cutter(monkeypatch, behavior):
    """Stand in for create_region and the measuring of the cut.

    create_region writes the cut and records the parent it saw. The measure
    records its arguments and returns ``counts``, and whether the source has a
    ``mesh_config``, ``configured``, which a test may change.
    """
    calls = {
        "parents": [],
        "measured": [],
        "counts": {"0": (500, 500)},
        "configured": True,
    }

    def run(mesh_dir, parent, **kwargs):
        directory = Path(mesh_dir)
        calls["parents"].append((directory / parent).resolve())
        for name in (parent.replace("parent", "region", 1), "region.graph.info"):
            (directory / name).write_text(f"cut {name}")
        return done_future()

    def measure(source, cut, refinement, **kwargs):
        calls["measured"].append((source, cut, refinement, kwargs))
        regions = {
            path: {"core_cells": core, "in_cut": inside}
            for path, (core, inside) in calls["counts"].items()
        }
        return done_future({"regions": regions, "configured": calls["configured"]})

    monkeypatch.setattr(behavior, "install_limited_area", AsyncMock())
    monkeypatch.setattr(behavior, "_run_create_region", Mock(side_effect=run))
    monkeypatch.setattr(behavior, "_finish_refined_cut", Mock(side_effect=measure))
    return calls


def test_a_cut_of_a_refined_mesh_is_valid(behavior):
    behavior._validate_mesh_config(CUT)
    for shape in ("ellipse", "polygon", "channel"):
        block = {
            "ellipse": {
                "center_lat": 40.0,
                "center_lon": -100.0,
                "semi_major_axis_km": 900.0,
                "semi_minor_axis_km": 500.0,
            },
            "polygon": {
                "vertices": [[35, -105], [45, -105], [45, -95], [35, -95]],
                "inside_lat": 40,
                "inside_lon": -100,
            },
            "channel": {"upper_lat": 50.0, "lower_lat": 30.0},
        }[shape]
        behavior._validate_mesh_config(
            {**CUT, "regional": {"create_region": {shape: block}}}
        )


async def test_a_cut_apart_from_every_region_is_refused_before_any_work(
    behavior, pipeline, cutter, tmp_path
):
    far = {
        **CUT,
        "regional": {
            "create_region": {
                "circle": {"center_lat": -30.0, "center_lon": 80.0, "radius_km": 800}
            }
        },
    }
    with pytest.raises(ValueError, match="apart from every refinement region"):
        await behavior.generate_mesh(far, str(tmp_path / "meshes"))
    assert pipeline.calls == [] and not (tmp_path / "meshes").exists()


async def test_a_refined_cut_of_a_mesh_with_static_fields_is_measured_from_its_grid_file(
    behavior, pipeline, start, cutter, tmp_path
):
    """The grid file has the mesh_config that the cut is given."""
    meshes = tmp_path / "meshes"
    refinement = behavior._refinement(REQUEST)
    entry, _ = behavior._made_entry("120km", meshes, refinement)
    await behavior.generate_mesh({**CUT, "name": "first"}, str(meshes))
    static = entry / "refined.static.nc"
    static.write_text("the grid and its static fields")
    result = await behavior.generate_mesh(CUT, str(meshes))
    # Cut from the static file, which makes the cut one, and measured from the grid
    assert cutter["parents"][-1] == static
    assert result["static"] == str(meshes / "cut" / "cut.static.nc")
    measured_source, cut = cutter["measured"][-1][:2]
    assert (measured_source, cut) == (str(entry / "refined.grid.nc"), result["static"])
    assert result["source"]["static"] == str(static)


async def test_a_refined_mesh_is_cut_from_the_shared_refined_mesh(
    behavior, pipeline, start, cutter, tmp_path
):
    meshes = tmp_path / "meshes"
    refinement = behavior._refinement(REQUEST)
    entry, _ = behavior._made_entry("120km", meshes, refinement)
    result = await behavior.generate_mesh(CUT, str(meshes))
    # The refined global mesh is made in the shared directory, and cut
    assert pipeline.steps().count("jigsaw") == 1
    assert cutter["parents"] == [entry / "refined.grid.nc"]
    mesh_dir = meshes / "cut"
    assert result["grid"] == str(mesh_dir / "cut.grid.nc")
    assert not Path(result["grid"]).is_symlink()
    source = result["source"]
    assert source["grid"] == str(entry / "refined.grid.nc")
    assert source["reused"] is False and source["cells"] == pipeline.prepared["points"]
    assert source["generated"]["refinements"][0]["path"] == "0"
    assert source["quality"]["report_file"] == str(entry / "refined.quality.json")
    # Measured on compute, against the refined mesh's own regions
    ((measured_source, cut, regions, kwargs),) = cutter["measured"]
    assert (measured_source, cut) == (source["grid"], result["grid"])
    assert regions == refinement and kwargs["executor"] == ["compute"]
    assert result["cut_regions"] == {
        "0": {"core_cells": 500, "in_cut": 500, "holds": "whole"}
    }
    assert "cut_warning" not in result
    record = json.loads((mesh_dir / "cut.mesh.json").read_text())
    assert record["cut_regions"] == result["cut_regions"]
    assert "cut_warning" not in record
    assert record["mesh"]["refinement"] == behavior._mesh_identity(CUT)["refinement"]
    assert record["mesh"]["regional"] == CUT["regional"]
    # Reused, with what it holds and its source's report
    again = await behavior.generate_mesh(CUT, str(meshes))
    assert again["reused"] is True and again["cut_regions"] == result["cut_regions"]
    assert "cut_warning" not in again
    assert again["source"]["reused"] is True
    assert again["source"]["quality"]["report_file"] == source["quality"]["report_file"]
    # The refined global mesh of the same regions, by name, is the one cut
    globe = await behavior.generate_mesh(REQUEST, str(meshes))
    assert pipeline.steps().count("jigsaw") == 1
    assert Path(globe["grid"]).resolve() == Path(source["grid"])
    # Replaced, it is cut again, from the same shared mesh
    replaced = await behavior.generate_mesh(CUT, str(meshes), overwrite=True)
    assert len(cutter["parents"]) == 2 and pipeline.steps().count("jigsaw") == 1
    assert replaced["cut_regions"] == result["cut_regions"]
    assert replaced["source"]["reused"] is True


async def test_a_refined_cut_s_partitions_keep_its_record(
    monkeypatch, behavior, pipeline, start, cutter, tmp_path
):
    meshes = str(tmp_path / "meshes")
    first = await behavior.generate_mesh(CUT, meshes)

    async def partition(graph, ranks):
        for rank in ranks:
            Path(f"{graph}.part.{rank}").write_text("parts")
        return {rank: f"{graph}.part.{rank}" for rank in ranks}

    monkeypatch.setattr(behavior, "partition_mesh", partition)
    again = await behavior.generate_mesh({**CUT, "init_ranks": 4}, meshes)
    assert again["cut_regions"] == first["cut_regions"]
    record = json.loads((tmp_path / "meshes" / "cut" / "cut.mesh.json").read_text())
    assert record["cut_regions"] == first["cut_regions"]
    assert set(record["partitions"]) == {"4"}


async def test_a_cut_holds_each_core_whole_in_part_or_not_at_all(
    behavior, pipeline, start, cutter, tmp_path
):
    cutter["counts"] = {"0": (500, 120), "0.0": (300, 0), "1": (200, 200)}
    regions, warning = await behavior._measure_refined_cut(
        "/g/refined.grid.nc", tmp_path / "cut.grid.nc", {}
    )
    assert warning is None
    assert {path: region["holds"] for path, region in regions.items()} == {
        "0": "part",
        "0.0": "none",
        "1": "whole",
    }
    assert regions["0"] == {"core_cells": 500, "in_cut": 120, "holds": "part"}


async def test_a_cut_of_a_refined_mesh_without_its_config_says_so(
    monkeypatch, behavior, pipeline, start, cutter, tmp_path
):
    cutter["configured"] = False
    meshes = tmp_path / "meshes"
    result = await behavior.generate_mesh(CUT, str(meshes))
    warning = result["cut_warning"]
    assert result["source"]["grid"] in warning
    assert "has no mesh_config" in warning and "no refinement zones" in warning
    # Still measured
    assert result["cut_regions"]["0"]["holds"] == "whole"
    record_path = meshes / "cut" / "cut.mesh.json"
    assert json.loads(record_path.read_text())["cut_warning"] == warning

    # Kept as the record is written again for a partition, and when reused
    async def partition(graph, ranks):
        for rank in ranks:
            Path(f"{graph}.part.{rank}").write_text("parts")
        return {rank: f"{graph}.part.{rank}" for rank in ranks}

    monkeypatch.setattr(behavior, "partition_mesh", partition)
    again = await behavior.generate_mesh({**CUT, "init_ranks": 4}, str(meshes))
    assert again["reused"] is True and again["cut_warning"] == warning
    assert json.loads(record_path.read_text())["cut_warning"] == warning
    # And when replaced from the same source
    replaced = await behavior.generate_mesh(CUT, str(meshes), overwrite=True)
    assert replaced["cut_warning"] == warning
    # A replacement whose source has one has no warning
    cutter["configured"] = True
    fixed = await behavior.generate_mesh(CUT, str(meshes), overwrite=True)
    assert "cut_warning" not in fixed
    assert "cut_warning" not in json.loads(record_path.read_text())


async def test_a_cut_holding_no_core_cell_fails_and_keeps_the_refined_mesh(
    behavior, pipeline, start, cutter, tmp_path
):
    # Near enough to pass the bounds, but holding only transition cells
    cutter["counts"] = {"0": (500, 0)}
    meshes = tmp_path / "meshes"
    with pytest.raises(ValueError, match="holds no cell of any refinement region"):
        await behavior.generate_mesh(CUT, str(meshes))
    assert not (meshes / "cut").exists()
    entry, _ = behavior._made_entry("120km", meshes, behavior._refinement(REQUEST))
    assert (entry / "refined.grid.nc").is_file()


@pytest.mark.parametrize(
    ("future", "message"),
    [
        (done_future(error=OSError("worker lost")), "failed: worker lost"),
        (done_future({"error": "No module named 'netCDF4'"}), "failed: No module"),
    ],
)
async def test_a_cut_that_cannot_be_measured_fails(
    monkeypatch, behavior, pipeline, start, cutter, tmp_path, future, message
):
    monkeypatch.setattr(behavior, "_finish_refined_cut", Mock(return_value=future))
    with pytest.raises(RuntimeError, match=f"Measuring the refined cut {message}"):
        await behavior.generate_mesh(CUT, str(tmp_path / "meshes"))
    assert not (tmp_path / "meshes" / "cut").exists()


async def test_a_refined_cut_has_one_plot(
    monkeypatch, behavior, pipeline, start, cutter, tmp_path
):
    image = tmp_path / "meshes" / "cut" / "cut.png"

    async def plot(static, **options):
        image.write_bytes(b"png")
        return [str(image)], None

    draw = AsyncMock(side_effect=plot)
    monkeypatch.setattr(behavior, "_plot", draw)
    monkeypatch.setattr(behavior, "install_plotting", AsyncMock())
    request = {**CUT, "plot": True}
    assert (await behavior.generate_mesh(request, str(tmp_path / "meshes")))[
        "plots"
    ] == [str(image)]
    # Reused with its one image, though the refinement has a region
    again = await behavior.generate_mesh(request, str(tmp_path / "meshes"))
    assert again["plots"] == [str(image)] and draw.await_count == 1


def test_finishing_a_refined_cut(tmp_path, arrays, behavior):
    refinement = behavior._refinement(REQUEST)
    config = config_of(refinement)
    source = refined_mesh(tmp_path / "global.nc", arrays, config)
    # The cut is the same cells, with those south of 40N in boundary layers
    points = arrays["points"]
    lat = np.degrees(np.arcsin(points[:, 2]))
    mask = np.where(lat < 40.0, 3, 0)
    cut = write_mesh(tmp_path / "cut.nc", arrays, mask=mask)
    result = _MeshBehavior._finish_refined_cut.func(
        behavior, str(source), str(cut), refinement
    )
    zones = dict(R.zones(refinement, points))
    core = int(zones["core 0"].sum())
    assert result == {
        "regions": {
            "0": {
                "core_cells": core,
                "in_cut": int((zones["core 0"] & (mask == 0)).sum()),
            }
        },
        "configured": True,
    }
    assert 0 < result["regions"]["0"]["in_cut"] < core
    with Dataset(cut) as dataset:
        assert dataset.getncattr("mesh_config") == config
    # A source without one leaves the cut without one too
    plain = refined_mesh(tmp_path / "plain.nc", arrays, None)
    other = write_mesh(tmp_path / "other.nc", arrays)
    result = _MeshBehavior._finish_refined_cut.func(
        behavior, str(plain), str(other), refinement
    )
    assert result["regions"]["0"]["in_cut"] == core
    assert result["configured"] is False
    with Dataset(other) as dataset:
        assert "mesh_config" not in dataset.ncattrs()


def test_finishing_a_refined_cut_says_numpy_is_missing(tmp_path, behavior, monkeypatch):
    monkeypatch.setitem(sys.modules, "numpy", None)
    result = _MeshBehavior._finish_refined_cut.func(behavior, "a", "b", {})
    assert "Install chiltepin[mpas]" in result["error"]


def test_the_cells_of_a_made_mesh():
    assert _MeshBehavior._made_cells("x1.2562", None) == 2562
    assert _MeshBehavior._made_cells("refined", {"cells": 46552}) == 46552
    # A record without a count, or with one that is not a number, has none
    assert _MeshBehavior._made_cells("refined", {}) is None
    assert _MeshBehavior._made_cells("refined", {"cells": "many"}) is None
    assert _MeshBehavior._made_cells("refined", None) is None


async def test_a_refined_cut_and_a_plain_cut_of_one_name_differ(
    behavior, pipeline, start, cutter, tmp_path
):
    meshes = str(tmp_path / "meshes")
    plain = {key: value for key, value in CUT.items() if key != "refinements"}
    await behavior.generate_mesh(CUT, meshes)
    with pytest.raises(FileExistsError, match="of a refined global mesh, not a"):
        await behavior.generate_mesh(plain, meshes)
    differences = behavior._mesh_differences(
        behavior._mesh_identity(plain), behavior._mesh_identity(CUT)
    )
    assert (
        "it is a create_region circle, not a create_region circle of a "
        in (differences[0])
    )


def test_requested_resolutions_are_by_region():
    request = {
        "resolution": "240km",
        "refinements": [
            {
                "resolution": "60km",
                "circle": CIRCLE,
                "refinements": [{"resolution": "7.5km", "circle": CIRCLE}],
            },
            {"resolution": "49.87km", "circle": CIRCLE},
        ],
    }
    assert _MeshBehavior._requested_resolutions(request) == {
        "background": "240km",
        "0": "60km",
        "0.0": "7.5km",
        "1": "49.87km",
    }
    assert _MeshBehavior._requested_resolutions({"resolution": "15km"}) == {}
    # The background a request leaves out is 120 km
    assert _MeshBehavior._requested_resolutions(
        {"refinements": [{"resolution": "30km", "circle": CIRCLE}]}
    ) == {"background": "120km", "0": "30km"}


def test_a_cut_s_boundary_layers_are_a_zone_of_their_own(tmp_path, arrays):
    outer = {"resolution_km": 1000.0, "circle": {**CIRCLE, "radius_km": 6000.0}}
    refinement = R.refinement_of(2000.0, [outer], "linear", 0.01)
    path = refined_mesh(tmp_path / "m.nc", arrays, config_of(refinement))
    whole = check_mesh(str(path))["measurements"]["refinement_zones"]
    with Dataset(path, "a") as ds:
        cells = ds.dimensions["nCells"].size
        mask = np.zeros(cells, dtype=np.int32)
        # Every fourth cell, wherever it is, as a boundary layer
        mask[::4] = 1
        ds.createVariable("bdyMaskCell", "i4", ("nCells",))[:] = mask
    report = check_mesh(str(path))
    zones = report["measurements"]["refinement_zones"]
    assert list(zones)[-1] == "boundary layers"
    assert zones["boundary layers"]["cells"] == int((mask > 0).sum())
    assert sum(z["cells"] for z in zones.values()) == cells
    # The others lose those cells
    assert zones["core 0"]["cells"] < whole["core 0"]["cells"]


async def test_siblings_that_meet_are_given_by_their_paths(behavior):
    near = {**CIRCLE, "center_lon": CIRCLE["center_lon"] + 20.0}
    request = {
        "resolution": "120km",
        "refinements": [
            {"resolution": "30km", "circle": CIRCLE},
            {"resolution": "30km", "circle": near},
        ],
    }
    result = _MeshBehavior._check_refinement_overlaps.func(
        behavior, behavior._refinement(request)
    )
    ((meeting),) = result["meeting"]
    assert meeting["paths"] == ["0", "1"]
    assert result["error"] == meeting["reason"]
    assert meeting["reason"].startswith(
        "The transitions of refinements[0] and refinements[1] overlap"
    )
    with pytest.raises(mesh_module.SiblingsMeet) as info:
        await behavior._check_overlaps(request)
    assert info.value.meeting == result["meeting"]
