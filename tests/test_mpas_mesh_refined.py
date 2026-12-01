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
            "refinements are for a global mesh, and cannot be combined with regional",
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
            "ellipse, polygon, refinements",
        ),
        ({"refinements": [{"circle": CIRCLE}]}, "is missing resolution"),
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
    assert pipeline.steps() == [
        "sphtri_subdiv",
        "jigsaw",
        "prepare",
        "mkgrid",
        "quality",
    ]
    # The background is divided, and the size grid and start points are
    # prepared after it, on compute
    assert pipeline.calls[0][1:3] == (str(mesh_dir), 63)
    ((directory, refinement, kwargs),) = start
    assert directory == str(mesh_dir) and kwargs["executor"] == ["compute"]
    assert refinement == behavior._refinement(REQUEST)
    # mkgrid's inputs are of the refinement, and its spacing is the finest
    assert pipeline.refinements == [(refinement, HFUN)]
    assert pipeline.calls[3][2] == pytest.approx(30.0 * 1000.0)
    assert pipeline.calls[4][1:] == (str(mesh_dir / "refined.static.nc"), 30.0)
    # Not shared: the mesh is the name's own
    assert result["static"] == str(mesh_dir / "refined.static.nc")
    assert not Path(result["static"]).is_symlink()
    assert not (meshes / "made").exists()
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
    assert result["quality"]["report_file"] == str(mesh_dir / "refined.quality.json")
    # The large files are gone
    names = sorted(path.name for path in mesh_dir.iterdir())
    assert names == [
        "GEOM.msh",
        "ICOS.msh",
        "MESH.jig",
        "refined.graph.info",
        "refined.mesh.json",
        "refined.quality.json",
        "refined.static.nc",
    ]
    record = json.loads((mesh_dir / "refined.mesh.json").read_text())
    assert record["generated"] == generated
    assert (
        record["mesh"]["refinement"] == behavior._mesh_identity(REQUEST)["refinement"]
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
    replaced = await behavior.generate_mesh(REQUEST, meshes, overwrite=True)
    assert pipeline.steps().count("jigsaw") == runs + 1
    # Its own report, where the mesh is now
    assert replaced["quality"]["report_file"] == first["quality"]["report_file"]
    assert Path(replaced["quality"]["report_file"]).is_file()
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

    async def plot(static):
        for image in images:
            image.write_bytes(b"png")
        return [str(image) for image in images], None

    draw = AsyncMock(side_effect=plot)
    monkeypatch.setattr(behavior, "_plot", draw)
    monkeypatch.setattr(behavior, "install_plotting", AsyncMock())
    result = await behavior.generate_mesh(request, str(tmp_path / "meshes"))
    assert result["plots"] == [str(image) for image in images]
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
