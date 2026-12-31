# SPDX-License-Identifier: Apache-2.0
"""Tests of the requests of prompts that ask for refinements.

The model's answers are written here, and the places are boxes of longitude
and latitude, so the shapes are fitted as the agent fits them, and each
request is checked as ``generate_mesh()`` and its overlap task check it.
"""

import math
import re

import numpy as np
import pytest
from pydantic import ValidationError
from shapely.geometry import box

from chiltepin.agents.mpas import _mesh_prompt as prompt
from chiltepin.agents.mpas import _refinement
from chiltepin.agents.mpas._mesh_prompt import MeshPromptResponse, RefinementAnswer
from chiltepin.agents.mpas._region_shapes import _unit
from chiltepin.agents.mpas.mesh import _MeshBehavior

# Places, as (west, south, east, north)
PLACES = {
    "Big": (-115, 28, -80, 48),
    "Middle": (-108, 34, -92, 44),
    "Small": (-101, 37, -97, 40),
    "Other": (-86, 29, -82, 33),
    "Far": (100, -40, 104, -36),
    "Hole": (-100, 38, -99, 39),
    # Wider than a hemisphere with its margin, as a polygon
    "Huge": (-160, 0, -20, 75),
    # Too wide for a polygon at all
    "Vast": (-170, -5, -10, 80),
    # Whose cut fits, and whose core, past the cut, does not
    "Wide": (-150, 0, -30, 75),
    # On opposite sides of the globe, on the equator
    "Zero": (-10, -10, 10, 10),
    "Antipode": (170, -10, 190, 10),
    # Beside Small, too close for 3 km cells apart
    "Beside": (-96.5, 37, -92.5, 40),
    # Big's two ends, with a gap between them
    "West": (-115, 28, -105, 48),
    "East": (-90, 28, -80, 48),
    # About as narrow as a 3 km region can be
    "Narrow": (-100.2, 37.6, -97.8, 39.4),
    # Of sizes a 3 km Narrow's parent, or Hole's limited area, is wide enough
    # for at 3 times its resolution and not 4, or at neither
    "Eight": (-103, 35.3, -95, 41.7),
    "Six": (-102, 36.1, -96, 40.9),
    "Five": (-101.5, 36.5, -96.5, 40.5),
}


@pytest.fixture
def looked_up(monkeypatch):
    """Look places up in ``PLACES``, recording what each lookup is asked."""
    from chiltepin.agents.mpas import _geo_lookup

    calls = []

    def lookup(names, data_dir, exclude_names, nominatim_contact, cache_dir):
        calls.append((names, exclude_names, data_dir, nominatim_contact, cache_dir))
        if len(names) > 1:
            # Several places, as a merged refinement has
            from shapely.ops import unary_union

            return unary_union([box(*PLACES[name]) for name in names])
        (name,) = names
        name = SAME.get(name, name)
        if name == "Ring":
            # Points around the equator, which no shape holds
            return _unit(np.linspace(0, 360, 72, endpoint=False), np.zeros(72))
        return box(*PLACES[name])

    monkeypatch.setattr(_geo_lookup, "lookup_region", lookup)
    return calls


@pytest.fixture
def behavior(tmp_path):
    return _MeshBehavior(str(tmp_path / "work"))


def request(text, **fields):
    """Return the request of a prompt and the model's answer to it."""
    values = {"name": "mesh", "region_names": []}
    answer = MeshPromptResponse(**{**values, **fields})
    config, fallback = prompt.mesh_request(answer, "/data", 50, prompt=text)
    assert fallback is None
    return config


def checked(behavior, config):
    """Return a request's refinement, checked as the agent checks it."""
    behavior._validate_mesh_config(config)
    refinement = behavior._refinement(config)
    _refinement.check_overlaps(refinement)
    return refinement


def km(value):
    """Return an inferred resolution as the agent writes it, to 0.01 km."""
    return prompt.normalize_resolution(round(value, 2))


def made(value):
    """Return the resolution a written one is made at, at its division."""
    return _refinement.snapped_km(value)[0]


def shape_of(block):
    ((shape, value),) = (
        (key, value)
        for key, value in block.items()
        if key not in ("resolution", "refinements")
    )
    return shape, value


# The answer


def test_refinement_answers_are_normalized():
    answer = RefinementAnswer(
        resolution="3 kilometers",
        region_names="['Colorado']",
        shape="Circle",
        inside="null",
    )
    assert answer.resolution == "3km"
    assert answer.region_names == ["Colorado"]
    assert answer.shape == "circle"
    assert answer.inside is None
    assert RefinementAnswer(resolution="none", inside=" 2 ").inside == 2
    assert RefinementAnswer(resolution="null").resolution is None
    assert RefinementAnswer(resolution="  ").resolution is None
    assert RefinementAnswer(inside=None).inside is None


@pytest.mark.parametrize(
    ("inside", "message"),
    [
        (True, "inside must be a refinement's number"),
        ("first", "inside must be a refinement's number"),
        (-1, "inside must be 0 or more"),
    ],
)
def test_invalid_insides(inside, message):
    with pytest.raises(ValidationError, match=message):
        RefinementAnswer(inside=inside)


@pytest.mark.parametrize(
    ("value", "profile"),
    [
        ("Smooth step", "smoothstep"),
        ("sigmoid", "smoothstep"),
        ("linear", "linear"),
        ("null", None),
        ("", None),
        (None, None),
    ],
)
def test_transition_profiles(value, profile):
    answer = MeshPromptResponse(name="g", transition_profile=value)
    assert answer.transition_profile == profile


@pytest.mark.parametrize("scale", [0, -1, math.inf, math.nan])
def test_invalid_transition_scales(scale):
    with pytest.raises(ValidationError, match="transition_scale must be greater"):
        MeshPromptResponse(name="g", transition_scale=scale)


@pytest.mark.parametrize(
    ("refinements", "message"),
    [
        ([{"resolution": "3km"}], "refinement 0 needs the names of the places"),
        (
            [{"region_names": ["Big"]}, {"region_names": ["Small"], "inside": 2}],
            "refinement 1 has inside 2, but inside must be the number of an "
            "earlier refinement",
        ),
    ],
)
def test_invalid_refinement_lists(refinements, message):
    with pytest.raises(ValidationError, match=message):
        MeshPromptResponse(name="g", refinements=refinements)


def test_a_band_refinement_needs_no_places():
    answer = MeshPromptResponse(
        name="g",
        refinements=[
            {
                "resolution": "30km",
                "shape": "channel",
                "region_names": ["Tropics"],
                "upper_lat": -23.44,
                "lower_lat": 23.44,
            }
        ],
    )
    (band,) = answer.refinements
    assert band.region_names == []
    assert (band.lower_lat, band.upper_lat) == (-23.44, 23.44)


def test_a_resolution_and_background_can_be_left_out():
    answer = MeshPromptResponse(name="g", background_resolution="null")
    assert answer.resolution is None and answer.background_resolution is None


def test_a_mesh_without_refinements_or_a_resolution_is_60_km(looked_up):
    assert request("A global mesh") == {"resolution": "60km", "name": "mesh"}


def test_the_system_prompt_describes_refinements():
    text = prompt.system_prompt()
    for field in (
        "refinements",
        "inside",
        "background_resolution",
        "transition_profile",
    ):
        assert f"- {field}" in text or f"{field}:" in text


# Global meshes


def test_a_nested_global_request(looked_up, behavior):
    config = request(
        "A 60 km global mesh with 15 km over Big and 3 km over Small in it",
        resolution="60km",
        refinements=[
            {"resolution": "15km", "region_names": ["Big"]},
            {"resolution": "3km", "region_names": ["Small"], "inside": 0},
        ],
    )
    assert config["resolution"] == "60km" and config["name"] == "mesh"
    assert "regional" not in config and "transition_profile" not in config
    (big,) = config["refinements"]
    (small,) = big["refinements"]
    assert (big["resolution"], small["resolution"]) == ("15km", "3km")
    for block in (big, small):
        shape, value = shape_of(block)
        assert shape == "polygon" and list(value) == ["vertices"]
        assert len(value["vertices"]) <= 24
    refinement = checked(behavior, config)
    parent, child = refinement["regions"]
    # The child and its transition are in the parent's core, with room
    assert _refinement.overreach_km(child, parent) < 0
    assert [names for names, *_ in looked_up] == [["Small"], ["Big"]]


def test_left_out_resolutions_are_four_times_their_coarsest_child(looked_up, behavior):
    config = request(
        "A global mesh with 3 km over Small and 4 km over Other, both in Big",
        refinements=[
            {"region_names": ["Big"]},
            {"resolution": "3km", "region_names": ["Small"], "inside": 0},
            {"resolution": "4km", "region_names": ["Other"], "inside": 0},
        ],
    )
    (big,) = config["refinements"]
    assert big["resolution"] == km(4 * made(4))
    assert config["resolution"] == km(4 * made(round(4 * made(4), 2)))
    assert [child["resolution"] for child in big["refinements"]] == ["3km", km(4)]
    checked(behavior, config)


def test_the_background_of_siblings_is_four_times_the_coarsest(looked_up, behavior):
    config = request(
        "A global mesh with 15 km over Big and 4 km over Far",
        refinements=[
            {"resolution": "15km", "region_names": ["Big"]},
            {"resolution": "4km", "region_names": ["Far"]},
        ],
    )
    assert config["resolution"] == "60km"
    assert [r["resolution"] for r in config["refinements"]] == ["15km", km(4)]
    assert len(checked(behavior, config)["regions"]) == 2


def test_siblings_whose_transitions_meet_are_refused(looked_up, behavior):
    config = request(
        "A global 60 km mesh with 3 km over Small and 3 km over Other",
        resolution="60km",
        refinements=[
            {"resolution": "3km", "region_names": ["Small"]},
            {"resolution": "3km", "region_names": ["Other"]},
        ],
    )
    with pytest.raises(ValueError, match="transitions of refinements"):
        checked(behavior, config)


def test_the_global_resolution_wins_over_a_background_resolution(looked_up):
    config = request(
        "A global 120 km mesh with 15 km over Big",
        resolution="120km",
        background_resolution="240km",
        refinements=[{"resolution": "15km", "region_names": ["Big"]}],
    )
    assert config["resolution"] == "120km"
    config = request(
        "A global mesh with 15 km over Big in a 120 km background",
        background_resolution="120km",
        refinements=[{"resolution": "15km", "region_names": ["Big"]}],
    )
    assert config["resolution"] == "120km"


@pytest.mark.parametrize(
    ("text", "shape", "made", "count"),
    [
        ("3 km in a circle over Small", "circle", "circle", None),
        ("3 km in an ellipse over Small", "ellipse", "ellipse", None),
        ("3 km in a rectangle over Small", "rectangle", "polygon", 4),
        ("3 km in a polygon over Small", "polygon", "polygon", 24),
        # A shape the prompt does not name is the model's guess
        ("3 km over Small", "circle", "polygon", 24),
    ],
)
def test_refinement_shapes(looked_up, behavior, text, shape, made, count):
    config = request(
        f"A global mesh with {text}",
        refinements=[{"resolution": "3km", "region_names": ["Small"], "shape": shape}],
    )
    (small,) = config["refinements"]
    found, value = shape_of(small)
    assert found == made
    if count is not None:
        assert len(value["vertices"]) <= count
    checked(behavior, config)


def test_without_the_prompt_the_answer_is_as_asked(looked_up):
    answer = MeshPromptResponse(
        name="mesh",
        refinements=[
            {"resolution": "3km", "region_names": ["Small"], "shape": "circle"}
        ],
    )
    config, _ = prompt.mesh_request(answer, "/data", 50)
    assert shape_of(config["refinements"][0])[0] == "circle"


def test_places_are_looked_up_with_what_they_leave_out(monkeypatch, looked_up):
    answer = MeshPromptResponse(
        name="mesh",
        refinements=[
            {"resolution": "3km", "region_names": ["Small"], "exclude_names": ["Hole"]}
        ],
    )
    prompt.mesh_request(answer, "/data", 50, "me@example.org", "/cache")
    assert looked_up == [(["Small"], ["Hole"], "/data", "me@example.org", "/cache")]


def test_transitions_are_passed_on_and_fitted(looked_up, behavior):
    refinements = [
        {"resolution": "15km", "region_names": ["Big"]},
        {"resolution": "3km", "region_names": ["Small"], "inside": 0},
    ]
    plain = request("A global mesh", refinements=refinements)
    config = request(
        "A global mesh with smooth transitions twice as wide",
        refinements=refinements,
        transition_profile="smoothstep",
        transition_scale=2,
    )
    assert config["transition_profile"] == "smoothstep"
    assert config["transition_scale"] == 2
    parent, child = checked(behavior, config)["regions"]
    assert _refinement.overreach_km(child, parent) < 0
    # The parent grows to hold the child's wider transition
    wide = _refinement.reach_km(*shape_of(config["refinements"][0]))
    assert wide > _refinement.reach_km(*shape_of(plain["refinements"][0]))


# Limited areas


def test_a_limited_area_is_a_refinement_holding_the_others(looked_up, behavior):
    config = request(
        "A 15 km limited area mesh of Big with 3 km over Small",
        resolution="15km",
        region_names=["Big"],
        refinements=[{"resolution": "3km", "region_names": ["Small"]}],
    )
    assert config["resolution"] == "60km"
    ((method, cut),) = config["regional"].items()
    assert method == "create_region"
    ((cut_shape, cut_block),) = cut.items()
    assert cut_shape == "polygon" and "inside_lat" in cut_block
    (area,) = config["refinements"]
    assert area["resolution"] == "15km"
    assert [r["resolution"] for r in area["refinements"]] == ["3km"]
    shape, core = shape_of(area)
    assert shape == "polygon" and list(core) == ["vertices"]
    refinement = checked(behavior, config)
    # The cut's boundary layers have the area's cells
    rows = prompt.CUT_BOUNDARY_ROWS * refinement["regions"][0]["resolution_km"]
    edge = _refinement.boundary_points(cut_shape, cut_block, 20)
    assert max(_refinement.signed_distance(shape, core, p) for p in edge) < -rows
    assert all(
        _refinement.cut_may_hold(cut_shape, cut_block, region)
        for region in refinement["regions"]
    )


@pytest.mark.parametrize(
    ("text", "fields", "background", "area"),
    [
        # The area is four times its coarsest refinement, and the background
        # four times the area
        ("A limited area mesh of Big with 3 km over Small", {}, "48km", "12km"),
        (
            "A 15 km limited area mesh of Big with 3 km over Small, cut from a "
            "120 km mesh",
            {"resolution": "15km", "background_resolution": "120km"},
            "120km",
            "15km",
        ),
    ],
)
def test_limited_area_resolutions(looked_up, behavior, text, fields, background, area):
    config = request(
        text,
        region_names=["Big"],
        refinements=[{"resolution": "3km", "region_names": ["Small"]}],
        **fields,
    )
    assert config["resolution"] == background
    assert config["refinements"][0]["resolution"] == area
    checked(behavior, config)


@pytest.mark.parametrize(
    ("text", "shape", "made"),
    [
        (
            "A 15 km circle of Big as a limited area, 3 km over Small",
            "circle",
            "circle",
        ),
        (
            "A 15 km ellipse limited area mesh of Big, 3 km over Small",
            "ellipse",
            "ellipse",
        ),
        ("A 15 km limited area mesh of Big with 3 km over Small", "circle", "polygon"),
    ],
)
def test_limited_area_shapes(looked_up, behavior, text, shape, made):
    config = request(
        text,
        resolution="15km",
        region_names=["Big"],
        shape=shape,
        method="create_region",
        refinements=[{"resolution": "3km", "region_names": ["Small"]}],
    )
    (cut_shape,) = config["regional"]["create_region"]
    assert cut_shape == made
    assert shape_of(config["refinements"][0])[0] == made
    checked(behavior, config)


# What cannot be made


def nested(levels):
    """Return refinements nested ``levels`` deep, each in the one before."""
    return [
        {
            "resolution": "3km",
            "region_names": ["Small"],
            "inside": level - 1 if level else None,
        }
        for level in range(levels)
    ]


@pytest.mark.parametrize(
    ("text", "fields", "message"),
    [
        (
            "A 15 km project_hexes mesh of Big with 3 km over Small",
            {"region_names": ["Big"], "method": "project_hexes"},
            "project_hexes makes only uniform meshes",
        ),
        (
            "A global mesh with 15 km over Big in a channel",
            {
                "refinements": [
                    {"resolution": "15km", "region_names": ["Big"], "shape": "channel"}
                ]
            },
            "refinement 0 is a channel, which needs upper_lat and lower_lat, or "
            "refinements inside it",
        ),
        (
            "A global mesh without Hole, with 3 km over Small",
            {"exclude_names": ["Hole"]},
            "cannot leave out Hole",
        ),
        (
            "A global limited area mesh with 3 km over Small",
            {"method": "create_region"},
            "A method is for a regional mesh",
        ),
        (
            "A global mesh with 30 km over the tropics",
            {"refinements": [{"resolution": "30km", "shape": "channel"}]},
            "refinement 0 is a channel, which needs upper_lat",
        ),
        (
            "A global mesh with 60 km in a polygon over Huge",
            {
                "refinements": [
                    {"resolution": "60km", "region_names": ["Huge"], "shape": "polygon"}
                ]
            },
            "The refinement over Huge does not fit a polygon. With its margin, "
            "the region reaches past a hemisphere.* Use a circle or an ellipse",
        ),
        (
            "A global mesh with 60 km over Ring",
            {"refinements": [{"resolution": "60km", "region_names": ["Ring"]}]},
            "The refinement over Ring fits no shape. As a polygon: .* As an? "
            "ellipse: .* As a circle: ",
        ),
        (
            "A 60 km limited area mesh of Ring with 15 km over Zero and Antipode",
            {
                "resolution": "60km",
                "region_names": ["Ring"],
                "refinements": [
                    {"resolution": "15km", "region_names": ["Zero"]},
                    {"resolution": "15km", "region_names": ["Antipode"]},
                ],
            },
            "The limited area over Ring does not fit a polygon.* The limited "
            "area over Ring does not fit a circle. The region surrounds",
        ),
        (
            "A global mesh with 3 km over Narrow inside Five",
            {
                "refinements": [
                    {"region_names": ["Five"]},
                    {"resolution": "3km", "region_names": ["Narrow"], "inside": 0},
                ]
            },
            "The refinement over Five needs a resolution the prompt gives: at 9km it "
            "is under 100 cells across. It must be coarser than its "
            "refinements' 3km.",
        ),
        (
            "A limited area mesh of Five with 3 km over Hole",
            {
                "region_names": ["Five"],
                "refinements": [{"resolution": "3km", "region_names": ["Hole"]}],
            },
            "The limited area over Five needs a resolution the prompt gives: at",
        ),
        (
            "A global 60 km mesh with 20 km over Big inside Huge",
            {
                "resolution": "60km",
                "refinements": [
                    {"region_names": ["Huge"]},
                    {"resolution": "20km", "region_names": ["Big"], "inside": 0},
                ],
            },
            "The refinement over Huge needs a resolution the prompt gives: none can "
            "be inferred. It must be coarser than its refinements' 20km and finer "
            "than 60km.",
        ),
        (
            "A limited area mesh of Huge with 12 km over Big, cut from a 30 km mesh",
            {
                "region_names": ["Huge"],
                "background_resolution": "30km",
                "refinements": [{"resolution": "12km", "region_names": ["Big"]}],
            },
            "The limited area over Huge needs a resolution the prompt gives: none can "
            "be inferred",
        ),
        (
            "A 60 km limited area polygon mesh of Wide with 15 km over Big",
            {
                "resolution": "60km",
                "shape": "polygon",
                "region_names": ["Wide"],
                "refinements": [{"resolution": "15km", "region_names": ["Big"]}],
            },
            "The limited area over Wide does not fit a polygon. With its margin",
        ),
        (
            "A 60 km limited area polygon mesh of Vast with 15 km over Big",
            {
                "resolution": "60km",
                "shape": "polygon",
                "region_names": ["Vast"],
                "refinements": [{"resolution": "15km", "region_names": ["Big"]}],
            },
            "The limited area over Vast does not fit a polygon. The region reaches",
        ),
        (
            "A global 20000 km mesh with 60 km over Big",
            {
                "resolution": "20000km",
                "refinements": [{"resolution": "60km", "region_names": ["Big"]}],
            },
            "The background is 20000km, coarser than the 5120km a global mesh can "
            "be made at",
        ),
        (
            "A global mesh with 0.001 km over Small",
            {"refinements": [{"resolution": "0.001km", "region_names": ["Small"]}]},
            "The background needs a resolution the prompt gives: it must be coarser "
            "than 0.001km, and from 0.91km to 5120km",
        ),
        (
            "A global mesh with 15 km over Small inside 3 km over Big",
            {
                "refinements": [
                    {"resolution": "3km", "region_names": ["Big"]},
                    {"resolution": "15km", "region_names": ["Small"], "inside": 0},
                ]
            },
            "A refinement's resolution must be finer than the one around it, and the "
            "refinement over Small is 15km, not finer than 3km",
        ),
        (
            "A global mesh with finer cells over Small",
            {"refinements": [{"region_names": ["Small"]}]},
            "The refinement over Small needs a resolution",
        ),
        (
            "A global mesh nested six deep",
            {"refinements": nested(6)},
            "nested at most 5 levels deep, and the one over Small is 6",
        ),
        (
            "A limited area mesh of Big nested five deep",
            {"region_names": ["Big"], "refinements": nested(5)},
            "at most 4 levels deep in a limited area",
        ),
    ],
)
def test_what_cannot_be_made_is_refused(looked_up, text, fields, message):
    values = {"refinements": [{"resolution": "3km", "region_names": ["Small"]}]}
    with pytest.raises(ValueError, match=message) as info:
        request(text, **{**values, **fields})
    # Only nesting too deep is for the model to fix, of these
    assert isinstance(info.value, prompt.UnfitAnswer) == ("levels deep" in message)


def test_a_method_the_prompt_does_not_name_is_ignored(looked_up):
    config = request(
        "A 15 km mesh of Big with 3 km over Small",
        resolution="15km",
        region_names=["Big"],
        method="project_hexes",
        refinements=[{"resolution": "3km", "region_names": ["Small"]}],
    )
    assert list(config["regional"]) == ["create_region"]


def test_a_shape_the_prompt_does_not_name_on_a_global_mesh_is_ignored(looked_up):
    config = request(
        "A global mesh with 3 km over Small",
        shape="rectangle",
        refinements=[{"resolution": "3km", "region_names": ["Small"]}],
    )
    assert "regional" not in config


def test_a_shape_on_a_global_mesh_is_its_refinements(looked_up):
    config = request(
        "A global mesh with a 3 km circle over Small and 3 km over Far",
        shape="circle",
        refinements=[
            {"resolution": "3km", "region_names": ["Small"]},
            {"resolution": "3km", "region_names": ["Far"], "shape": "polygon"},
        ],
    )
    small, far = config["refinements"]
    assert shape_of(small)[0] == "circle" and shape_of(far)[0] == "polygon"


def test_a_place_too_wide_for_a_polygon_is_an_ellipse(looked_up, behavior):
    config = request(
        "A global mesh with 60 km over Huge",
        refinements=[{"resolution": "60km", "region_names": ["Huge"]}],
    )
    assert shape_of(config["refinements"][0])[0] == "ellipse"
    checked(behavior, config)


def test_a_limited_area_too_wide_for_a_polygon_is_an_ellipse(looked_up, behavior):
    config = request(
        "A 60 km limited area mesh of Wide with 15 km over Big",
        resolution="60km",
        region_names=["Wide"],
        refinements=[{"resolution": "15km", "region_names": ["Big"]}],
    )
    assert list(config["regional"]["create_region"]) == ["ellipse"]
    assert shape_of(config["refinements"][0])[0] == "ellipse"
    checked(behavior, config)


@pytest.mark.parametrize(
    ("text", "fields"),
    [
        (
            "A global mesh with 3 km over Narrow inside Eight",
            {
                "refinements": [
                    {"region_names": ["Eight"]},
                    {"resolution": "3km", "region_names": ["Narrow"], "inside": 0},
                ]
            },
        ),
        (
            # Hole is too narrow for its cells, which the agent's checks
            # refuse later, so only the limited area's resolution counts here
            "A limited area mesh of Six with 3 km over Hole",
            {
                "region_names": ["Six"],
                "refinements": [{"resolution": "3km", "region_names": ["Hole"]}],
            },
        ),
    ],
)
def test_a_region_too_narrow_at_four_times_is_three_times(looked_up, text, fields):
    config = request(text, **fields)
    (parent,) = config["refinements"]
    assert parent["resolution"] == km(3 * 3)
    assert config["resolution"] == km(4 * made(9))


def test_a_narrow_region_at_three_times_is_valid(looked_up, behavior):
    config = request(
        "A global mesh with 3 km over Narrow inside Eight",
        refinements=[
            {"region_names": ["Eight"]},
            {"resolution": "3km", "region_names": ["Narrow"], "inside": 0},
        ],
    )
    checked(behavior, config)


@pytest.mark.parametrize("outer", ["background", "refinement"])
def test_an_inferred_resolution_is_finer_than_what_holds_it(looked_up, behavior, outer):
    inner = [
        {"region_names": ["Big"]},
        {"resolution": "15km", "region_names": ["Big"], "inside": 0},
    ]
    if outer == "background":
        config = request("A global 60 km mesh", resolution="60km", refinements=inner)
        (parent,) = config["refinements"]
    else:
        held = [
            {
                **entry,
                "inside": entry["inside"] + 1 if entry.get("inside") is not None else 0,
            }
            for entry in inner
        ]
        config = request(
            "A global mesh with 60 km over Huge",
            refinements=[{"resolution": "60km", "region_names": ["Huge"]}, *held],
        )
        ((parent,),) = [config["refinements"][0]["refinements"]]
    # 4 times 15 km is the resolution it is in, so it is 3 times
    assert parent["resolution"] == km(45)
    checked(behavior, config)


def test_inferred_resolutions_are_finer_than_a_given_one_above_them(looked_up):
    config = request(
        "A global mesh with 3 km over Small in Middle in Big, in 40 km over Huge",
        refinements=[
            {"resolution": "40km", "region_names": ["Huge"]},
            {"region_names": ["Big"], "inside": 0},
            {"region_names": ["Middle"], "inside": 1},
            {"resolution": "3km", "region_names": ["Small"], "inside": 2},
        ],
    )
    (huge,) = config["refinements"]
    (big,) = huge["refinements"]
    (middle,) = big["refinements"]
    # Middle is 4 times Small's, and Big 3 times Middle's, as 4 times is not
    # finer than Huge's
    assert middle["resolution"] == "12km"
    assert big["resolution"] == km(36)


def test_resolutions_are_written_as_given_or_to_hundredths(looked_up, behavior):
    config = request(
        "A global mesh with 7 km over Big and 2.7 km over Small in it",
        refinements=[
            {"resolution": "7km", "region_names": ["Big"]},
            {"region_names": ["Small"], "inside": 0},
            {"resolution": "1.1km", "region_names": ["Hole"], "inside": 1},
        ],
    )
    (big,) = config["refinements"]
    (small,) = big["refinements"]
    (hole,) = small["refinements"]
    # 7 km and 1.1 km are made at other spacings, and are written as given
    assert made(7) != 7 and made(1.1) != 1.1
    assert (big["resolution"], hole["resolution"]) == ("7km", "1.1km")
    # Small's is 4 times 1.1 km's spacing, to 0.01 km, and the background's
    # 4 times 7 km's
    assert small["resolution"] == km(4 * made(1.1)) == "4.4km"
    assert config["resolution"] == km(4 * made(7))
    assert re.fullmatch(r"[0-9]+(\.[0-9]{1,2})?km", config["resolution"])


# How checks' names of regions are said


def test_refinement_labels_of_a_global_mesh():
    answer = MeshPromptResponse(
        name="g",
        refinements=[
            {"resolution": "15km", "region_names": ["Big"]},
            {"resolution": "4km", "region_names": ["Far"]},
            {"resolution": "3km", "region_names": ["Small", "Hole"], "inside": 0},
        ],
    )
    assert prompt.refinement_labels(answer) == {
        "refinements[0]": "the refinement over Big",
        "refinements[0].refinements[0]": "the refinement over Small, Hole",
        "refinements[1]": "the refinement over Far",
    }


def test_refinement_labels_of_a_limited_area():
    answer = MeshPromptResponse(
        name="l",
        region_names=["Big"],
        refinements=[{"resolution": "3km", "region_names": ["Small"]}],
    )
    assert prompt.refinement_labels(answer) == {
        "refinements[0]": "the limited area over Big",
        "refinements[0].refinements[0]": "the refinement over Small",
    }
    assert prompt.refinement_labels(MeshPromptResponse(name="u")) == {}


# Resolutions at the ends of what can be made


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        (
            {"refinements": [{"resolution": "5200km", "region_names": ["Big"]}]},
            "The refinement over Big is 5200km, coarser than the 5120km",
        ),
        (
            {
                "region_names": ["Big"],
                "resolution": "6000km",
                "refinements": [{"resolution": "60km", "region_names": ["Big"]}],
            },
            "The limited area over Big is 6000km, coarser than the 5120km",
        ),
        (
            {"refinements": [{"resolution": "2000km", "region_names": ["Huge"]}]},
            "The background needs a resolution the prompt gives: it must be coarser "
            "than 2000km, and from 0.91km to 5120km",
        ),
    ],
)
def test_resolutions_too_coarse_for_a_mesh(looked_up, fields, message):
    with pytest.raises(ValueError, match=message):
        request("A mesh", **fields)


def test_a_coarse_region_has_a_background_three_times_it(looked_up):
    config = request(
        "A global mesh with 1500 km over Huge",
        refinements=[{"resolution": "1500km", "region_names": ["Huge"]}],
    )
    assert config["resolution"] == km(3 * made(1500))


def test_refinements_finer_than_a_global_mesh_are_left_to_generate_mesh(looked_up):
    # generate_mesh takes refinements finer than its finest global mesh
    config = request(
        "A global mesh with 0.4 km over Hole",
        refinements=[{"resolution": "0.4km", "region_names": ["Hole"]}],
    )
    assert config["refinements"][0]["resolution"] == "0.4km"


# Limited areas past a hemisphere


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        (
            {"resolution": "300km", "refinements": [{"resolution": "60km"}]},
            "^The limited area over Big does not fit a polygon. The region reaches "
            "92 degrees .* The limited area over Big does not fit an ellipse: with "
            "its refinements' transitions, it reaches 111 degrees from its middle, "
            "past a hemisphere. The limited area over Big does not fit a circle: "
            ".* past a hemisphere. Ask for a global mesh with these refinements "
            "instead, or for finer cells in the limited area.$",
        ),
        # 4 and 3 times 30 km are both too coarse for these transitions
        (
            {"refinements": [{"resolution": "30km"}], "transition_scale": 3},
            "^At 120km: The limited area over Big does not fit a polygon.* At 90km: "
            "The limited area over Big does not fit a polygon.* past a "
            "hemisphere. Ask for a global mesh",
        ),
    ],
)
def test_a_limited_area_past_a_hemisphere_is_refused(looked_up, fields, message):
    fields["refinements"][0]["region_names"] = ["Big"]
    text = "A polygon limited area mesh of Big"
    with pytest.raises(ValueError, match=message):
        request(text, region_names=["Big"], **fields)


def test_a_limited_area_past_a_hemisphere_at_four_times_is_three(looked_up):
    # Big is too narrow for 40 km cells, which the agent's checks refuse
    # later, so only the limited area's resolution counts here
    config = request(
        "A limited area mesh of Big",
        region_names=["Big"],
        transition_scale=2,
        refinements=[{"resolution": "40km", "region_names": ["Big"]}],
    )
    assert config["refinements"][0]["resolution"] == "120km"


def test_a_limited_area_whose_cut_fails_at_four_times_is_three(monkeypatch, looked_up):
    from chiltepin.agents.mpas import _region_shapes

    fit = _region_shapes.regional_config

    def regional_config(points, method, shape, area, margin):
        if area > 100:
            raise _region_shapes.RegionTooLarge("Too large")
        return fit(points, method, shape, area, margin)

    monkeypatch.setattr(_region_shapes, "regional_config", regional_config)
    # Wide enough at any resolution, so only the cut decides
    monkeypatch.setattr(_refinement, "MIN_CELLS_ACROSS", 1)
    config = request(
        "A limited area mesh of Big",
        region_names=["Big"],
        refinements=[{"resolution": "30km", "region_names": ["Big"]}],
    )
    assert config["refinements"][0]["resolution"] == "90km"


@pytest.mark.parametrize(
    ("shape", "block", "degrees"),
    [
        ("circle", {"center_lat": 0, "center_lon": 0, "radius_km": 5000}, 44.96),
        (
            "ellipse",
            {
                "center_lat": 0,
                "center_lon": 0,
                "semi_major_axis_km": 11000,
                "semi_minor_axis_km": 3000,
                "orientation_degrees": 0,
            },
            98.92,
        ),
        # From the inside point, not the middle of the vertices
        (
            "polygon",
            {
                "vertices": [[0, 0], [0, 10], [10, 10], [10, 0]],
                "inside_lat": 1,
                "inside_lon": 1,
            },
            math.degrees(
                _refinement._angle(_refinement.unit(1, 1), _refinement.unit(10, 10))
            ),
        ),
    ],
)
def test_how_far_a_cut_reaches(shape, block, degrees):
    assert prompt.cut_reach_degrees(shape, block) == pytest.approx(degrees, abs=0.01)


def test_a_limited_area_has_a_background_three_times_it_if_need_be(looked_up):
    config = request(
        "A 1500 km limited area mesh of Huge with 400 km over Big",
        resolution="1500km",
        region_names=["Huge"],
        shape="circle",
        refinements=[{"resolution": "400km", "region_names": ["Big"]}],
    )
    assert config["resolution"] == km(3 * made(1500))


def test_a_refinement_too_fine_for_a_background_to_be_inferred(looked_up):
    with pytest.raises(ValueError) as info:
        request(
            "A global mesh with 0.2 km over Hole",
            refinements=[{"resolution": "0.2km", "region_names": ["Hole"]}],
        )
    assert str(info.value) == (
        "The background needs a resolution the prompt gives: it must be coarser "
        "than 0.2km, and from 0.91km to 5120km"
    )


def test_messages_write_each_region_s_own_resolution(looked_up):
    # 990 km and 1000 km are made at one spacing
    assert made(990) == made(1000)
    with pytest.raises(ValueError) as info:
        request(
            "A global mesh with 990 km over Small inside 1000 km over Big",
            refinements=[
                {"resolution": "1000km", "region_names": ["Big"]},
                {"resolution": "990km", "region_names": ["Small"], "inside": 0},
            ],
        )
    assert str(info.value).endswith(
        "the refinement over Small is 990km, not finer than 1000km"
    )


# Whether an answer given again still refines the places of the first


def answers(*refinements, **fields):
    return MeshPromptResponse(name="m", refinements=list(refinements), **fields)


SAME = {"BIG": "Big", "the small one": "Small"}


def outline(names, exclude):
    (name,) = names
    return box(*PLACES[SAME.get(name, name)])


@pytest.mark.parametrize(
    ("again", "left_out"),
    [
        # Written another way, and put inside the region holding it
        (
            [
                {"resolution": "15km", "region_names": ["BIG"]},
                {"resolution": "3km", "region_names": ["the small one"], "inside": 0},
            ],
            [],
        ),
        # Covered by a larger region at its resolution
        ([{"resolution": "3km", "region_names": ["Big"]}], []),
        # Left out, though Small is in Big's coarser cells
        ([{"resolution": "15km", "region_names": ["Big"]}], ["Small at 3km or finer"]),
        # At coarser cells than it was given
        (
            [
                {"resolution": "15km", "region_names": ["Big"]},
                {"resolution": "5km", "region_names": ["Small"], "inside": 0},
            ],
            ["Small at 3km or finer"],
        ),
        ([{"resolution": "3km", "region_names": ["Small"]}], ["Big at 15km or finer"]),
    ],
)
def test_places_left_out(looked_up, again, left_out):
    earlier = answers(
        {"resolution": "15km", "region_names": ["Big"]},
        {"resolution": "3km", "region_names": ["Small"]},
    )
    config = request("A global mesh", refinements=again)
    assert prompt.places_left_out(earlier, config, outline) == left_out


def test_places_left_out_of_a_limited_area(looked_up):
    earlier = answers(
        {"resolution": "3km", "region_names": ["Small"]}, region_names=["Big"]
    )
    inside = request(
        "A limited area mesh of Big",
        region_names=["BIG"],
        refinements=[{"resolution": "3km", "region_names": ["Small"]}],
    )
    assert prompt.places_left_out(earlier, inside, outline) == []
    smaller = request(
        "A limited area mesh of Middle",
        region_names=["Middle"],
        refinements=[{"resolution": "3km", "region_names": ["Small"]}],
    )
    assert prompt.places_left_out(earlier, smaller, outline) == ["Big"]


def test_places_left_out_holds_every_part_of_a_place(looked_up):
    from shapely.geometry import MultiPolygon

    # Small, with an island beyond it
    islands = MultiPolygon([box(*PLACES["Small"]), box(-95.5, 38, -95.2, 38.3)])
    earlier = answers({"resolution": "3km", "region_names": ["Islands"]})
    main = request(
        "A global mesh", refinements=[{"resolution": "3km", "region_names": ["Small"]}]
    )

    def lookup(names, exclude):
        return islands if names == ["Islands"] else outline(names, exclude)

    assert prompt.places_left_out(earlier, main, lookup) == ["Islands at 3km or finer"]
    both = request(
        "A global mesh",
        refinements=[{"resolution": "3km", "region_names": ["Middle"]}],
    )
    assert prompt.places_left_out(earlier, both, lookup) == []


def test_places_left_out_of_a_fitted_ellipse_and_without_exclusions(looked_up):
    earlier = answers(
        {"resolution": "15km", "region_names": ["Big"], "exclude_names": ["Middle"]},
        {"resolution": "15km", "region_names": ["Far"], "shape": "ellipse"},
    )
    config = request(
        "A global mesh with an ellipse",
        refinements=[
            {
                "resolution": "15km",
                "region_names": ["Big"],
                "exclude_names": ["Middle"],
            },
            {"resolution": "15km", "region_names": ["Far"], "shape": "ellipse"},
        ],
    )

    def lookup(names, exclude):
        # Big without Middle, as a lookup leaving it out gives it
        place = outline(names, exclude)
        for name in exclude:
            place = place.difference(box(*PLACES[name]))
        return place

    assert prompt.places_left_out(earlier, config, lookup) == []


def test_multi_shape_messages_name_shapes_and_leave_out_advice(looked_up):
    with pytest.raises(ValueError) as info:
        request(
            "A global mesh with 60 km over Ring",
            refinements=[{"resolution": "60km", "region_names": ["Ring"]}],
        )
    message = str(info.value)
    assert "As an ellipse: " in message and "As a polygon: " in message
    assert "Use a circle" not in message


def test_a_limited_area_gives_each_reason_once(monkeypatch, looked_up):
    from chiltepin.agents.mpas import _region_shapes

    def regional_config(points, method, shape, area, margin):
        raise _region_shapes.RegionTooLarge("Too large.", [("create_region", "circle")])

    monkeypatch.setattr(_region_shapes, "regional_config", regional_config)
    with pytest.raises(ValueError) as info:
        request(
            "A limited area mesh of Big",
            region_names=["Big"],
            refinements=[{"resolution": "30km", "region_names": ["Big"]}],
        )
    # One reason, though both 120 km and 90 km were tried, without advice to
    # try what was tried
    assert str(info.value) == (
        "The limited area over Big does not fit a polygon. Too large. The limited "
        "area over Big does not fit an ellipse. Too large. The limited area over "
        "Big does not fit a circle. Too large."
    )


def test_places_left_out_between_the_regions_of_an_answer(looked_up):
    from shapely.geometry import MultiPolygon

    # A place of two ends and a part between them, inside the ends' hull
    parts = MultiPolygon(
        [box(*PLACES["West"]), box(*PLACES["East"]), box(-98, 37, -97, 38)]
    )
    earlier = answers({"resolution": "10km", "region_names": ["Parts"]})
    ends = request(
        "A global mesh",
        refinements=[
            {"resolution": "10km", "region_names": ["West"]},
            {"resolution": "10km", "region_names": ["East"]},
        ],
    )

    def lookup(names, exclude):
        return parts if names == ["Parts"] else outline(names, exclude)

    assert prompt.places_left_out(earlier, ends, lookup) == ["Parts at 10km or finer"]


# Answers read as the prompt means them


def test_a_refinement_inside_itself_is_inside_none():
    answer = MeshPromptResponse(
        name="g",
        refinements=[
            {"region_names": ["Big"], "inside": 0},
            {"region_names": ["Small"], "inside": 0},
        ],
    )
    assert [entry.inside for entry in answer.refinements] == [None, 0]


def limited(**fields):
    """Return the answer small models give for a global mesh with refinements."""
    values = {
        "name": "m",
        "resolution": "15km",
        "region_names": ["Big"],
        "refinements": [
            {"resolution": "3km", "region_names": ["Small"]},
            {"resolution": "1km", "region_names": ["Hole"], "inside": 0},
        ],
    }
    return MeshPromptResponse(**{**values, **fields})


def test_a_global_prompt_answered_as_a_limited_area_is_global():
    meant = prompt.as_meant(
        limited(shape="circle"),
        "A global mesh with 15 km over Big in a circle, 3 km over Small, 1 km "
        "over Hole",
    )
    assert meant.is_global and meant.resolution is None and meant.shape is None
    assert [
        (entry.resolution, entry.region_names, entry.inside, entry.shape)
        for entry in meant.refinements
    ] == [
        ("15km", ["Big"], None, "circle"),
        ("3km", ["Small"], 0, None),
        ("1km", ["Hole"], 1, None),
    ]


@pytest.mark.parametrize(
    ("text", "fields"),
    [
        # Not global
        ("A 15 km mesh of Big with 3 km over Small", {}),
        # A limited area, cut from a global mesh
        ("A 15 km limited area mesh of Big, cut from a global 60 km mesh", {}),
        (
            "A 15 km mesh of Big cut from a 60 km global mesh",
            {"background_resolution": "60km"},
        ),
        # Global, without refinements to hold
        ("A global mesh of Big", {"refinements": []}),
        (None, {}),
    ],
)
def test_other_answers_are_as_they_are(text, fields):
    answer = limited(**fields)
    assert prompt.as_meant(answer, text) is answer


def test_global_is_not_read_in_a_place_s_name():
    answer = limited(region_names=["Global City"])
    assert (
        prompt.as_meant(answer, "A mesh of Global City with 3 km over Small") is answer
    )


def test_a_global_prompt_answered_as_a_limited_area_makes_a_global_mesh(
    looked_up, behavior
):
    answer = MeshPromptResponse(
        name="m",
        resolution="15km",
        region_names=["Big"],
        refinements=[{"resolution": "3km", "region_names": ["Small"], "inside": 0}],
    )
    config, _ = prompt.mesh_request(
        answer, "/data", 50, prompt="A global mesh with 15 km over Big, 3 km over Small"
    )
    assert "regional" not in config and config["resolution"] == "60km"
    (big,) = config["refinements"]
    (small,) = big["refinements"]
    assert (big["resolution"], small["resolution"]) == ("15km", "3km")
    checked(behavior, config)


@pytest.mark.parametrize("name", ["Global", "the World", "Earth", "worldwide"])
def test_the_globe_named_as_a_place_is_a_global_mesh(name):
    answer = MeshPromptResponse(name="g", region_names=[name, "Japan"])
    assert answer.region_names == ["Japan"]
    assert MeshPromptResponse(name="g", region_names=[name]).is_global


def test_a_global_prompt_answered_with_its_refinements_resolution_leaves_out_places():
    answer = limited(
        resolution="3km",
        shape="circle",
        refinements=[
            {"resolution": "3km", "region_names": ["Small"]},
            {"resolution": "3km", "region_names": ["Far"], "shape": "polygon"},
        ],
    )
    meant = prompt.as_meant(
        answer, "A global mesh with 3 km circles over Small and Far"
    )
    assert meant.is_global and meant.resolution is None
    assert [(e.region_names, e.inside, e.shape) for e in meant.refinements] == [
        (["Small"], None, "circle"),
        (["Far"], None, "polygon"),
    ]


@pytest.mark.parametrize(
    ("resolution", "kept"), [("15km", None), ("3km", None), ("60km", "60km")]
)
def test_a_global_resolution_no_coarser_than_its_refinements_is_left_out(
    resolution, kept
):
    answer = MeshPromptResponse(
        name="g",
        resolution=resolution,
        refinements=[
            {"resolution": "15km", "region_names": ["Big"]},
            {"resolution": "3km", "region_names": ["Small"], "inside": 0},
        ],
    )
    assert prompt.as_meant(answer, None).resolution == kept


# Bands of latitude


def tropics(**fields):
    return {
        "resolution": "30km",
        "shape": "channel",
        "upper_lat": 23.44,
        "lower_lat": -23.44,
        **fields,
    }


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"upper_lat": 30}, "needs both upper_lat and lower_lat"),
        ({"upper_lat": 30, "lower_lat": 30}, "upper_lat and lower_lat must differ"),
        ({"upper_lat": 95, "lower_lat": 0}, "A latitude must be from -90 to 90"),
    ],
)
def test_invalid_band_answers(fields, message):
    with pytest.raises(ValidationError, match=message):
        RefinementAnswer(shape="channel", **fields)


def test_latitudes_of_other_shapes_are_dropped():
    answer = RefinementAnswer(region_names=["Big"], upper_lat=10, lower_lat=0)
    assert answer.upper_lat is None and answer.lower_lat is None


def test_a_band_without_latitudes_needs_refinements_inside_it():
    answer = MeshPromptResponse(
        name="g", refinements=[{"shape": "channel"}, tropics(inside=0)]
    )
    assert answer.refinements[0].upper_lat is None


def band_request(text, **fields):
    config = request(text, **fields)
    return config, [shape_of(block) for block in config["refinements"]]


def test_a_band_refinement(looked_up, behavior):
    config, ((shape, block),) = band_request(
        "A global 240 km mesh with 30 km over the tropics",
        resolution="240km",
        refinements=[tropics()],
    )
    assert shape == "channel" and block == {"upper_lat": 23.44, "lower_lat": -23.44}
    checked(behavior, config)


@pytest.mark.parametrize(
    ("resolution", "world"), [("240km", "240km"), (None, "240km"), ("240km", None)]
)
def test_a_band_in_a_refinement_over_the_world_is_the_mesh_s(
    looked_up, behavior, resolution, world
):
    # As gpt-oss:20b answered it in CI: the band inside a refinement over the
    # world, which is the global mesh itself
    text = "A global 240 km mesh with 30 km over the tropics"
    answer = MeshPromptResponse(
        name="mesh",
        region_names=[],
        resolution=resolution,
        refinements=[
            {"resolution": world, "region_names": ["World"]},
            tropics(inside=0),
        ],
    )
    config, fallback = prompt.mesh_request(
        prompt.as_meant(answer, text), "/data", 50, prompt=text
    )
    assert fallback is None and config["resolution"] == "240km"
    ((shape, block),) = [shape_of(block) for block in config["refinements"]]
    assert shape == "channel" and block == {"upper_lat": 23.44, "lower_lat": -23.44}
    checked(behavior, config)
    assert looked_up == []


def test_refinements_over_the_world_are_left_out_of_a_global_mesh():
    answer = MeshPromptResponse(
        name="mesh",
        region_names=[],
        refinements=[
            {"resolution": "60km", "region_names": ["the World"]},
            {"resolution": "15km", "region_names": ["Big"], "inside": 0},
            {"region_names": ["Earth"], "inside": 0},
            {"resolution": "3km", "region_names": ["Small"], "inside": 2},
            # What a place leaves out of the world is not the whole globe
            {"resolution": "30km", "region_names": ["World"], "exclude_names": ["Big"]},
        ],
    )
    meant = prompt.as_meant(answer, None)
    # The mesh is at the outermost one's resolution, and those inside them are
    # inside what held them
    assert meant.resolution == "60km"
    assert [
        (entry.region_names, entry.exclude_names, entry.inside)
        for entry in meant.refinements
    ] == [(["Big"], [], None), (["Small"], [], None), (["World"], ["Big"], None)]
    # A limited area's are not the mesh, and are as they are
    regional = answer.model_copy(update={"region_names": ["Big"]})
    assert prompt.as_meant(regional, None) == regional


EVERY_CONTINENT = [
    "Africa",
    "Asia",
    "Europe",
    "North America",
    "South America",
    "Oceania",
    "Antarctica",
]


def test_a_band_in_a_refinement_over_every_continent_is_the_mesh_s(looked_up, behavior):
    # As gpt-oss:20b answered it in CI: the band inside a refinement over
    # every continent, for a prompt that names none
    text = "A global 240 km mesh with 30 km over the tropics"
    answer = MeshPromptResponse(
        name="mesh",
        region_names=[],
        resolution="240km",
        refinements=[
            {"resolution": "240km", "region_names": EVERY_CONTINENT},
            tropics(inside=0),
        ],
    )
    config, fallback = prompt.mesh_request(
        prompt.as_meant(answer, text), "/data", 50, prompt=text
    )
    assert fallback is None and config["resolution"] == "240km"
    ((shape, block),) = [shape_of(block) for block in config["refinements"]]
    assert shape == "channel" and block == {"upper_lat": 23.44, "lower_lat": -23.44}
    checked(behavior, config)
    assert looked_up == []


@pytest.mark.parametrize(
    "names",
    [
        # Australia is Oceania's other name, and the case is the model's
        [*EVERY_CONTINENT[:5], "AUSTRALIA", "antarctica"],
        [*EVERY_CONTINENT, "Oceania"],
    ],
)
def test_every_continent_by_other_names_is_the_whole_globe(names):
    answer = MeshPromptResponse(
        name="mesh",
        region_names=[],
        resolution="240km",
        refinements=[{"resolution": "60km", "region_names": names}],
    )
    assert prompt.as_meant(answer, "A global 240 km mesh").refinements == []


@pytest.mark.parametrize(
    ("names", "text"),
    [
        # Not every continent
        (EVERY_CONTINENT[:-1], "A global 240 km mesh with 60 km over the tropics"),
        # Every continent, and another place
        ([*EVERY_CONTINENT, "Big"], "A global 240 km mesh with 60 km over Big"),
        # A prompt that asks for the continents, or for land
        (EVERY_CONTINENT, "A global 240 km mesh with 60 km over every continent"),
        (EVERY_CONTINENT, "A global 240 km mesh with 60 km over land"),
        (EVERY_CONTINENT, "A global 240 km mesh with 60 km over Asia and Europe"),
        # Without the prompt, it cannot be known what was asked for
        (EVERY_CONTINENT, None),
    ],
)
def test_refinements_over_continents_that_are_meant_are_kept(names, text):
    answer = MeshPromptResponse(
        name="mesh",
        region_names=[],
        resolution="240km",
        refinements=[{"resolution": "60km", "region_names": names}],
    )
    assert prompt.as_meant(answer, text).refinements == answer.refinements


def test_a_band_without_latitudes_is_fitted_around_its_refinements(looked_up, behavior):
    config, ((shape, block),) = band_request(
        "A global mesh with 30 km over the tropics in a coarser band",
        refinements=[{"shape": "channel"}, tropics(inside=0)],
    )
    # The tropics, their transition, drawn in MARGIN_DIRECTIONS, and the margin
    from chiltepin.agents.mpas._region_shapes import MARGIN_DIRECTIONS

    width = _refinement.transition_width_km(30, made(90), 1.0, "linear")
    width /= math.cos(math.pi / MARGIN_DIRECTIONS)
    reach = 23.44 + math.degrees((width + 50) / _refinement.EARTH_RADIUS_KM)
    assert block["upper_lat"] == pytest.approx(reach, abs=0.02)
    assert block["lower_lat"] == -block["upper_lat"]
    checked(behavior, config)


def test_a_place_in_a_band(looked_up, behavior):
    config, ((shape, block),) = band_request(
        "A global mesh with 15 km over Big inside a 60 km band",
        refinements=[
            {"resolution": "60km", "shape": "channel"},
            {"resolution": "15km", "region_names": ["Big"], "inside": 0},
        ],
    )
    assert shape == "channel" and block["lower_lat"] < 28 < 48 < block["upper_lat"]
    checked(behavior, config)


def test_a_band_limited_area(looked_up, behavior):
    config = request(
        "A 60 km limited area channel mesh from 50S to 50N with 30 km over the tropics",
        resolution="60km",
        shape="channel",
        upper_lat=50,
        lower_lat=-50,
        refinements=[tropics(upper_lat=15, lower_lat=-15)],
    )
    assert config["regional"] == {
        "create_region": {"channel": {"upper_lat": 50.0, "lower_lat": -50.0}}
    }
    (area,) = config["refinements"]
    shape, core = shape_of(area)
    rows = math.degrees(prompt.CUT_BOUNDARY_ROWS * 60 / _refinement.EARTH_RADIUS_KM)
    assert shape == "channel"
    assert core["upper_lat"] == pytest.approx(50 + rows, abs=0.02)
    checked(behavior, config)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        (
            {
                "refinements": [
                    {"resolution": "60km", "region_names": ["Big"]},
                    tropics(upper_lat=40, lower_lat=30, inside=0),
                ]
            },
            "The band from 30N to 40N is inside the refinement over Big, and a band "
            "can be inside only another band",
        ),
        (
            {
                "resolution": "60km",
                "region_names": ["Big"],
                "refinements": [tropics(upper_lat=40, lower_lat=30)],
            },
            "The band from 30N to 40N is inside the limited area over Big",
        ),
    ],
)
def test_a_band_inside_another_shape_is_refused(looked_up, fields, message):
    # For the model to fix, when it is asked again
    with pytest.raises(prompt.UnfitAnswer, match=message):
        request("A mesh", **fields)


def test_a_band_named_as_the_mesh_of_a_global_prompt_is_a_refinement():
    answer = MeshPromptResponse(
        name="g",
        resolution="30km",
        background_resolution="240km",
        shape="channel",
        upper_lat=23.44,
        lower_lat=-23.44,
    )
    meant = prompt.as_meant(answer, "A global 240 km mesh with 30 km over the tropics")
    assert meant.is_global and meant.resolution == "240km"
    ((band),) = meant.refinements
    assert (band.shape, band.resolution, band.upper_lat) == ("channel", "30km", 23.44)
    # Not when the prompt asks for a limited area
    assert prompt.as_meant(answer, "A 30 km limited area of the tropics") is answer


def test_band_labels():
    answer = MeshPromptResponse(
        name="g", refinements=[{"shape": "channel"}, tropics(inside=0)]
    )
    assert prompt.refinement_labels(answer) == {
        "refinements[0]": "the band around its refinements",
        "refinements[0].refinements[0]": "the band from 23.44S to 23.44N",
    }
    area = MeshPromptResponse(
        name="l",
        shape="channel",
        upper_lat=50,
        lower_lat=-50,
        refinements=[tropics()],
    )
    assert prompt.refinement_labels(area)["refinements[0]"] == (
        "the band limited area from 50S to 50N"
    )


@pytest.mark.parametrize(
    ("again", "left_out"),
    [
        ([tropics()], []),
        ([tropics(upper_lat=30, lower_lat=-30)], []),
        (
            [tropics(upper_lat=20, lower_lat=-23.44)],
            ["the band from 23.44S to 23.44N at 30km or finer"],
        ),
        (
            [tropics(resolution="60km")],
            ["the band from 23.44S to 23.44N at 30km or finer"],
        ),
    ],
)
def test_bands_left_out(looked_up, again, left_out):
    earlier = MeshPromptResponse(
        name="m", refinements=[{"shape": "channel"}, tropics(inside=0)]
    )
    config = request("A global mesh", refinements=again)
    assert prompt.places_left_out(earlier, config, outline) == left_out


def test_a_band_limited_area_left_out(looked_up):
    earlier = MeshPromptResponse(
        name="l", shape="channel", upper_lat=50, lower_lat=-50, refinements=[tropics()]
    )
    narrower = request(
        "A limited area channel mesh",
        resolution="60km",
        shape="channel",
        upper_lat=30,
        lower_lat=-30,
        refinements=[tropics()],
    )
    assert prompt.places_left_out(earlier, narrower, outline) == [
        "the band from 50S to 50N"
    ]


@pytest.mark.parametrize(
    ("resolution", "background", "band_km", "global_km"),
    [
        ("30km", None, "30km", None),
        # Given the wrong way around
        ("240km", "60km", "60km", "240km"),
    ],
)
def test_a_band_as_the_mesh_of_a_global_prompt_without_refinements(
    resolution, background, band_km, global_km
):
    answer = MeshPromptResponse(
        name="g",
        resolution=resolution,
        background_resolution=background,
        shape="channel",
        method="project_hexes",
        upper_lat=60,
        lower_lat=20,
    )
    meant = prompt.as_meant(answer, "A global mesh with a band from 20N to 60N")
    assert meant.is_global and meant.method is None
    assert meant.resolution == global_km
    ((band),) = meant.refinements
    assert (band.resolution, band.lower_lat) == (band_km, 20)


def test_a_channel_around_the_globe_is_a_cut():
    answer = MeshPromptResponse(
        name="c", resolution="30km", shape="channel", upper_lat=10, lower_lat=-10
    )
    assert prompt.as_meant(answer, "A 30 km channel around the globe") is answer


def test_a_channel_cut_from_a_global_mesh_is_a_cut():
    answer = MeshPromptResponse(
        name="c",
        resolution="30km",
        background_resolution="60km",
        shape="channel",
        upper_lat=10,
        lower_lat=-10,
    )
    text = "A 30 km channel mesh from 10S to 10N, cut from a global 60 km mesh"
    assert "create_region" in prompt.methods_named(text)
    assert prompt.as_meant(answer, text) is answer


def test_the_globe_still_asks_for_a_global_mesh_of_places():
    meant = prompt.as_meant(limited(), "A mesh of the globe with 3 km over Small")
    assert meant.is_global


def test_a_band_s_own_edges_are_in_it(looked_up):
    edges = {"upper_lat": 73.67, "lower_lat": -46.41}
    earlier = MeshPromptResponse(name="m", refinements=[tropics(**edges)])
    config = request("A global mesh", refinements=[tropics(**edges)])
    assert prompt.places_left_out(earlier, config, outline) == []


def test_given_band_edges_are_kept_as_given(looked_up):
    config = request(
        "A global mesh with 30 km over the tropics in 60 km from 41.13S to 41.13N",
        refinements=[
            tropics(resolution="60km", upper_lat=41.13, lower_lat=-41.13),
            tropics(upper_lat=15, lower_lat=-15, inside=0),
        ],
    )
    (outer,) = config["refinements"]
    assert outer["channel"] == {"upper_lat": 41.13, "lower_lat": -41.13}


def test_a_band_fitted_around_a_polar_band(looked_up, behavior):
    config = request(
        "A global mesh with 30 km north of 60N in a coarser band",
        refinements=[
            {"shape": "channel", "resolution": "60km"},
            tropics(upper_lat=90, lower_lat=60, inside=0),
        ],
    )
    (outer,) = config["refinements"]
    assert outer["channel"]["upper_lat"] == 90.0
    checked(behavior, config)


# Merging siblings that are too close


def test_refinement_paths():
    answer = MeshPromptResponse(
        name="g",
        refinements=[
            {"resolution": "15km", "region_names": ["Big"]},
            {"resolution": "4km", "region_names": ["Far"]},
            {"resolution": "3km", "region_names": ["Small"], "inside": 0},
        ],
    )
    assert prompt.refinement_paths(answer) == {"0": 0, "0.0": 2, "1": 1}
    area = MeshPromptResponse(
        name="l",
        region_names=["Big"],
        refinements=[{"resolution": "3km", "region_names": ["Small"]}],
    )
    assert prompt.refinement_paths(area) == {"0.0": 0}


def meet(*pairs):
    label = _refinement.label
    return [
        {"paths": list(pair), "reason": f"{label(pair[0])} meets {label(pair[1])}"}
        for pair in pairs
    ]


def config_of_answer(answer):
    """Return a request with the answer's resolutions, as merge_siblings reads it."""
    blocks = {}
    for path, number in sorted(prompt.refinement_paths(answer).items()):
        entry = answer.refinements[number]
        block = {"resolution": entry.resolution or "1km", "circle": {}}
        *parent, _ = path.split(".")
        holder = blocks[".".join(parent)] if parent else None
        if holder is None:
            blocks.setdefault("", []).append(block)
        else:
            holder.setdefault("refinements", []).append(block)
        blocks[path] = block
    return {"refinements": blocks.get("", [])}


def test_siblings_of_one_resolution_are_merged():
    answer = MeshPromptResponse(
        name="g",
        refinements=[
            {"resolution": "15km", "region_names": ["Big"]},
            {"resolution": "3km", "region_names": ["Small"], "inside": 0},
            {
                "resolution": "3km",
                "region_names": ["Hole"],
                "inside": 0,
                "shape": "circle",
            },
            {
                "resolution": "3km",
                "region_names": ["Narrow"],
                "inside": 0,
                "shape": "circle",
            },
            {"resolution": "1km", "region_names": ["Six"], "inside": 2},
        ],
    )
    merged, merges = prompt.merge_siblings(
        answer, config_of_answer(answer), meet(("0.0", "0.1"), ("0.1", "0.2"))
    )
    assert [(e.region_names, e.inside, e.shape) for e in merged.refinements] == [
        (["Big"], None, None),
        (["Small", "Hole", "Narrow"], 0, None),
        (["Six"], 1, None),
    ]
    assert merges == [
        {
            "places": ["Small", "Hole", "Narrow"],
            "resolution": "3km",
            "reason": "The refinement over Small meets the refinement over Hole. "
            "The refinement over Hole meets the refinement over Narrow",
        }
    ]


def test_merged_siblings_keep_a_shape_they_share():
    answer = MeshPromptResponse(
        name="g",
        refinements=[
            {"resolution": "3km", "region_names": ["Small"], "shape": "circle"},
            {"resolution": "3km", "region_names": ["Hole"], "shape": "circle"},
        ],
    )
    merged, _ = prompt.merge_siblings(
        answer, config_of_answer(answer), meet(("0", "1"))
    )
    ((entry),) = merged.refinements
    assert entry.shape == "circle"


@pytest.mark.parametrize(
    "second",
    [
        {"resolution": "5km", "region_names": ["Hole"]},
        tropics(resolution="3km"),
    ],
    ids=["another resolution", "a band beside a place"],
)
def test_siblings_that_cannot_be_merged(second):
    answer = MeshPromptResponse(
        name="g",
        refinements=[{"resolution": "3km", "region_names": ["Small"]}, second],
    )
    merged, merges = prompt.merge_siblings(
        answer, config_of_answer(answer), meet(("0", "1"))
    )
    assert merged is answer and merges == []


def test_bands_merge_from_the_lowest_latitude_to_the_highest():
    answer = MeshPromptResponse(
        name="g",
        refinements=[
            tropics(upper_lat=20, lower_lat=-20),
            tropics(upper_lat=55, lower_lat=25),
        ],
    )
    merged, merges = prompt.merge_siblings(
        answer, config_of_answer(answer), meet(("0", "1"))
    )
    ((band),) = merged.refinements
    assert (band.lower_lat, band.upper_lat) == (-20, 55)
    assert merges[0]["places"] == [
        "the band from 20S to 20N",
        "the band from 25N to 55N",
    ]


def test_a_band_without_latitudes_merges_around_the_others():
    answer = MeshPromptResponse(
        name="g",
        refinements=[
            {"shape": "channel", "resolution": "60km"},
            tropics(resolution="60km", upper_lat=-50, lower_lat=-60),
            tropics(inside=0),
        ],
    )
    merged, _ = prompt.merge_siblings(
        answer, config_of_answer(answer), meet(("0", "1"))
    )
    assert (merged.refinements[0].lower_lat, merged.refinements[0].upper_lat) == (
        -60,
        -50,
    )


def test_a_limited_area_is_not_merged():
    answer = MeshPromptResponse(
        name="l",
        region_names=["Big"],
        refinements=[{"resolution": "3km", "region_names": ["Small"]}],
    )
    merged, merges = prompt.merge_siblings(
        answer, {"refinements": []}, meet(("0", "1"))
    )
    assert merged is answer and merges == []


def test_merged_siblings_make_one_region(looked_up, behavior):
    answer = MeshPromptResponse(
        name="m",
        refinements=[
            {"resolution": "3km", "region_names": ["Small"]},
            {"resolution": "3km", "region_names": ["Beside"]},
        ],
    )
    config, _ = prompt.mesh_request(answer, "/data", 50, prompt="Two places")
    meeting = _refinement.meeting_siblings(behavior._refinement(config))
    assert [m["paths"] for m in meeting] == [["0", "1"]]
    merged, merges = prompt.merge_siblings(answer, config, meeting)
    config, _ = prompt.mesh_request(merged, "/data", 50, prompt="Two places")
    (region,) = config["refinements"]
    assert merges[0]["places"] == ["Small", "Beside"]
    checked(behavior, config)


def test_a_place_another_sibling_leaves_out_is_not_merged():
    answer = MeshPromptResponse(
        name="g",
        refinements=[
            {"resolution": "3km", "region_names": ["Big"], "exclude_names": ["Small"]},
            {"resolution": "3km", "region_names": ["Small"]},
            {"resolution": "3km", "region_names": ["Far"]},
        ],
    )
    merged, merges = prompt.merge_siblings(
        answer, config_of_answer(answer), meet(("0", "1"), ("1", "2"))
    )
    # Small and Far merge, Big, which leaves Small out, does not
    assert [e.region_names for e in merged.refinements] == [["Big"], ["Small", "Far"]]
    assert merges[0]["places"] == ["Small", "Far"]


def test_mergeable_and_unmergeable_pairs():
    answer = MeshPromptResponse(
        name="g",
        refinements=[
            {"resolution": "3km", "region_names": ["Small"]},
            {"resolution": "5km", "region_names": ["Hole"]},
            {"resolution": "3km", "region_names": ["Far"]},
        ],
    )
    merged, merges = prompt.merge_siblings(
        answer, config_of_answer(answer), meet(("0", "1"), ("0", "2"))
    )
    assert [e.region_names for e in merged.refinements] == [["Small", "Far"], ["Hole"]]


def test_a_band_fitted_around_refinements_merged_with_a_given_one_holds_them(
    looked_up, behavior
):
    answer = MeshPromptResponse(
        name="m",
        refinements=[
            {"shape": "channel", "resolution": "60km"},
            tropics(resolution="60km", upper_lat=60, lower_lat=45),
            tropics(upper_lat=15, lower_lat=-15, inside=0),
        ],
    )
    config, _ = prompt.mesh_request(answer, "/data", 50, prompt="Bands")
    merged, _ = prompt.merge_siblings(answer, config, meet(("0", "1")))
    config, _ = prompt.mesh_request(merged, "/data", 50, prompt="Bands")
    ((band),) = config["refinements"]
    # From below its refinement's transition to the given band's top
    assert band["channel"]["upper_lat"] == 60 and band["channel"]["lower_lat"] < -20
    checked(behavior, config)


def test_a_chain_across_an_exclusion_merges_only_what_it_can():
    # A leaves out B's place, B meets C, and C meets A: B and C merge, and A,
    # which would leave out part of the merged region, does not
    answer = MeshPromptResponse(
        name="g",
        refinements=[
            {"resolution": "3km", "region_names": ["Big"], "exclude_names": ["Small"]},
            {"resolution": "3km", "region_names": ["Small"]},
            {"resolution": "3km", "region_names": ["Far"]},
        ],
    )
    merged, merges = prompt.merge_siblings(
        answer, config_of_answer(answer), meet(("1", "2"), ("0", "2"))
    )
    assert [e.region_names for e in merged.refinements] == [["Big"], ["Small", "Far"]]
    assert [m["places"] for m in merges] == [["Small", "Far"]]
