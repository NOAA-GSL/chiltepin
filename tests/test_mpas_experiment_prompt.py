# SPDX-License-Identifier: Apache-2.0
"""Tests of making an experiment's spec from a prompt and a template."""

import pytest

from chiltepin.agents.mpas import _experiment_prompt as prompt

TEMPLATE = {"experiments_dir": "/runs", "geog_dir": "/geog"}
MESH = {"resolution": "12km", "name": "europe", "regional": {}, "plot": True}


def data(**request):
    """An input data agent's result, for one cycle unless told otherwise."""
    return {"request": {"yyyymmddhh": "2024091212", **request}, "defaults": {}}


# Templates


def test_a_template_is_checked_and_copied():
    template = {
        **TEMPLATE,
        "input_data": {"stores": ["aws"]},
        "length_hours": 24,
        "cells_per_rank": 900,
        "cores_per_node": 96,
        "physics_suite": "mesoscale_reference",
    }
    checked = prompt.check_template(template)
    assert checked == template and checked is not template


@pytest.mark.parametrize(
    ("template", "message"),
    [
        ([], "The template must be a dict, got list"),
        ({**TEMPLATE, "ranks": 4}, "Unknown template keys: ranks. Valid keys"),
        ({"geog_dir": "/g"}, "needs experiments_dir, a path"),
        ({**TEMPLATE, "geog_dir": " "}, "needs geog_dir, a path"),
        ({**TEMPLATE, "cells_per_rank": 0}, "cells_per_rank must be a positive"),
        ({**TEMPLATE, "cores_per_node": True}, "cores_per_node must be a positive"),
        ({**TEMPLATE, "length_hours": 1.5}, "length_hours must be a positive"),
        ({**TEMPLATE, "input_data": "aws"}, "input_data must be a dict"),
    ],
)
def test_wrong_templates_are_refused(template, message):
    with pytest.raises(ValueError, match=message):
        prompt.check_template(template)


# The output interval


@pytest.mark.parametrize(
    ("text", "hours"),
    [
        ("a 48 hour forecast with hourly output", 1),
        ("a 48 hour forecast with Hourly History files", 1),
        ("a 48 hour forecast with 3-hourly output", 3),
        ("a 48 hour forecast with 3 hourly output", 3),
        ("a 48 hour forecast with 6 hour output", 6),
        ("a 48 hour forecast with 6h output", 6),
        ("a 48 hour forecast, output every 3 hours", 3),
        ("a 48 hour forecast, with output files every hour", 1),
        ("a 48 hour forecast, history each 2 hrs", 2),
        ("a 48 hour forecast", None),
        # The boundary conditions' interval is not the output's
        ("a 48 hour forecast with 6-hourly boundary conditions", None),
        ("a 48 hourly forecast", None),
        ("a 48 hour forecast with 0-hourly output", None),
        ("a 48 hour forecast with 3-hourly outputs", 3),
        ("a 48 hour forecast, outputs every 6 hours", 6),
        # Half-hourly is not a whole number of hours
        ("a 48 hour forecast with half-hourly output", None),
        # The first the prompt says
        ("hourly output to 24 hours, then 3-hourly output", 1),
        ("3-hourly output, and hourly output for the first day", 3),
    ],
)
def test_the_output_interval_is_read_from_the_prompt_s_words(text, hours):
    assert prompt.output_interval(text) == hours


# Ranks


@pytest.mark.parametrize(
    ("cells", "per_rank", "per_node", "ranks"),
    [
        # 12 km over CONUS: 2 nodes of 96 for the forecast, 1 for the conditions
        (167000, 870, 96, (192, 96, 96)),
        # 60 km over CONUS: a node, but at most a rank for each 100 cells
        (6700, 870, 96, (67, 67, 67)),
        # Storm Boris at 12 km: less than a node is a whole node
        (55034, 1000, 96, (96, 96, 96)),
        # Fewer than 100 cells still has a rank
        (50, 800, 96, (1, 1, 1)),
        # More cells a rank than the mesh has: a rank for each 100 cells
        (500, 1000, 96, (5, 5, 5)),
        # 5 nodes asked for, a rank for each 100 cells at most, in whole nodes
        (20000, 50, 96, (192, 96, 96)),
        # More than a node, not a whole number of them, is rounded up
        (100000, 1000, 96, (192, 96, 96)),
        # Exactly a node
        (96000, 1000, 96, (96, 96, 96)),
        # Without a node size, as counted
        (100000, 1000, None, (100, 100, 100)),
        # A tiny mesh still has a rank
        (10, 800, 96, (1, 1, 1)),
    ],
)
def test_ranks_for_a_mesh_s_cells(cells, per_rank, per_node, ranks):
    got = prompt.ranks_for(cells, per_rank, per_node)
    assert (got["forecast_ranks"], got["ics_ranks"], got["lbcs_ranks"]) == ranks


# The spec


def test_a_spec_from_the_prompt_and_the_template():
    template = {
        **TEMPLATE,
        "input_data": {"stores": ["aws"], "grid": "1p00"},
        "history_interval_hours": 3,
        "diagnostics_interval_hours": 3,
        "physics_suite": "mesoscale_reference",
        "time_step": 60,
        "mpassit_ranks": 8,
        "upp_ranks": 16,
        "cells_per_rank": 870,
        "cores_per_node": 96,
    }
    request = data(
        source="GFS",
        grid="0p25",
        forecast_length=48,
        lbc_interval_hours=3,
        ics_or_lbcs="both",
    )
    spec, defaults = prompt.spec_of(
        "a 48 hour 12 km forecast over central Europe with hourly output",
        template,
        MESH,
        request,
        167000,
        "/runs/europe",
        upp=True,
    )
    assert spec == {
        "experiment": "/runs/europe",
        "cycle": "2024091212",
        "mesh": MESH,
        # The prompt's grid replaces the template's
        "input_data": {"stores": ["aws"], "grid": "0p25", "source": "GFS"},
        "geog_dir": "/geog",
        "length_hours": 48,
        "lbc_interval_hours": 3,
        # The prompt's output replaces the template's
        "history_interval_hours": 1,
        "diagnostics_interval_hours": 1,
        "time_step": 60,
        "physics_suite": "mesoscale_reference",
        "mpassit_ranks": 8,
        "upp_ranks": 16,
        "forecast_ranks": 192,
        "ics_ranks": 96,
        "lbcs_ranks": 96,
    }
    assert set(defaults) == {
        "time_step",
        "physics_suite",
        "mpassit_ranks",
        "upp_ranks",
        "forecast_ranks",
        "ics_ranks",
        "lbcs_ranks",
    }
    assert defaults["forecast_ranks"] == (
        "for the mesh's 167000 cells, 870 a rank, rounded up to whole nodes of 96 "
        "cores, at most one rank for each 100 cells"
    )
    assert defaults["ics_ranks"] == "the forecast's, up to a node of 96 cores"


def test_the_template_gives_what_the_prompt_does_not_say():
    template = {
        **TEMPLATE,
        "length_hours": 24,
        "lbc_interval_hours": 3,
        "history_interval_hours": 6,
        "upp_ranks": 16,
    }
    # The input data agent gave its own interval of boundary conditions
    request = {
        "request": {"yyyymmddhh": "2024091212", "lbc_interval_hours": 6},
        "defaults": {"lbc_interval_hours": "6, since the prompt does not say"},
    }
    spec, defaults = prompt.spec_of(
        "a 12 km mesh over Europe", template, MESH, request, 8000, "/e", upp=False
    )
    assert (spec["length_hours"], spec["lbc_interval_hours"]) == (24, 3)
    assert spec["history_interval_hours"] == 6
    assert "diagnostics_interval_hours" not in spec
    # Without a UPP agent, the experiment takes no upp_ranks
    assert "upp_ranks" not in spec
    # The default cells a rank, and no node size
    assert spec["forecast_ranks"] == 10
    assert defaults["forecast_ranks"] == "for the mesh's 8000 cells, 800 a rank"
    assert defaults["ics_ranks"] == "the forecast's"
    assert defaults["length_hours"].startswith("the template's")
    assert defaults["lbc_interval_hours"].startswith("the template's")
    assert spec["input_data"] == {}


def test_the_prompt_s_interval_of_boundary_conditions_is_kept():
    template = {**TEMPLATE, "lbc_interval_hours": 6}
    spec, defaults = prompt.spec_of(
        "a mesh",
        template,
        MESH,
        data(forecast_length=24, lbc_interval_hours=3),
        8000,
        "/e",
        upp=False,
    )
    assert spec["lbc_interval_hours"] == 3
    assert "lbc_interval_hours" not in defaults


def test_a_global_mesh_s_request_has_no_interval_of_boundary_conditions():
    spec, _ = prompt.spec_of(
        "a mesh", TEMPLATE, MESH, data(forecast_length=24), 2562, "/e", upp=False
    )
    assert "lbc_interval_hours" not in spec


def test_several_cycles_are_refused():
    request = {
        "request": {"first_cycle": "2024091200", "last_cycle": "2024091400"},
        "defaults": {},
    }
    with pytest.raises(
        ValueError, match="runs of several cycles, from 2024091200 to 2024091400"
    ):
        prompt.spec_of("a mesh", TEMPLATE, MESH, request, 10, "/e", upp=False)


def test_a_forecast_without_a_length_is_refused():
    with pytest.raises(ValueError, match="does not say how long the forecast is"):
        prompt.spec_of("a mesh", TEMPLATE, MESH, data(), 10, "/e", upp=False)
