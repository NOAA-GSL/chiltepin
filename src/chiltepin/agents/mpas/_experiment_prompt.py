# SPDX-License-Identifier: Apache-2.0
"""Making an experiment's spec from a prompt, and a template of the rest.

``ExperimentAgent.spec_from_prompt()`` asks the mesh agent for the mesh a
prompt describes and the input data agent for its times, makes the mesh, and
makes the spec from them with these functions: the output interval a prompt
says, in its words, the ranks of a mesh's cells, and the spec itself, with what
the prompt leaves out from the caller's template. It imports only the standard
library, so the agent process can run it.
"""

import math
import re
from typing import Any

# The keys of a template: where the experiment goes, and what a prompt leaves
# out
TEMPLATE_KEYS = frozenset(
    (
        "experiments_dir",
        "geog_dir",
        "input_data",
        "length_hours",
        "lbc_interval_hours",
        "history_interval_hours",
        "diagnostics_interval_hours",
        "time_step",
        "physics_suite",
        "cells_per_rank",
        "cores_per_node",
        "mpassit_ranks",
        "upp_ranks",
    )
)
# The template's keys of whole numbers, which must be positive
_COUNT_KEYS = (
    "length_hours",
    "lbc_interval_hours",
    "history_interval_hours",
    "diagnostics_interval_hours",
    "time_step",
    "cells_per_rank",
    "cores_per_node",
    "mpassit_ranks",
    "upp_ranks",
)
# The forecast's cells a rank, by default, a count MPAS runs well at, which
# leaves each rank enough work on a regional mesh
DEFAULT_CELLS_PER_RANK = 800
# The fewest cells a rank of a forecast on whole nodes has, so a coarse mesh
# does not get more ranks than it has work for
MIN_CELLS_PER_RANK = 100

# The keys of the input data agent's request that go in the spec's input_data
INPUT_DATA_KEYS = ("source", "grid", "time_offset_hours")
# The output interval, in the prompt's words: "hourly output", "3-hourly
# output", "3 hour output", "output every 3 hours" and "history every hour",
# each with "output" or "history", so an interval of the boundary conditions,
# such as "6-hourly boundary conditions", is not taken for it. "Half-hourly" is
# not an interval of whole hours, so it is not taken for hourly.
_HOURS = r"(?:hours?|hrs?|h)"
_OUTPUT = r"(?:outputs?|history)"
_INTERVALS = (
    re.compile(rf"\b(\d+)[\s-]*hourly\s+{_OUTPUT}\b", re.IGNORECASE),
    re.compile(rf"(?<![\w-])hourly\s+{_OUTPUT}\b", re.IGNORECASE),
    re.compile(rf"\b(\d+)[\s-]*{_HOURS}\s+{_OUTPUT}\b", re.IGNORECASE),
    re.compile(
        rf"\b{_OUTPUT}(?:\s+\w+){{0,2}}?\s+(?:every|each)\s+(?:(\d+)\s*)?{_HOURS}\b",
        re.IGNORECASE,
    ),
)


def _positive_integer(value: Any) -> bool:
    """Whether a value is an int above 0, and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def check_template(template: Any) -> dict[str, Any]:
    """Return a copy of a template, checked.

    Parameters
    ----------
    template : Any
        The template, with ``experiments_dir`` and ``geog_dir``, and
        optionally the others of ``TEMPLATE_KEYS``

    Returns
    -------
    dict
        A copy of the template

    Raises
    ------
    ValueError
        If it is not a dict, has other keys, lacks ``experiments_dir`` or
        ``geog_dir``, or has a count that is not a positive integer, or an
        ``input_data`` that is not a dict.
    """
    if not isinstance(template, dict):
        raise ValueError(f"The template must be a dict, got {type(template).__name__}")
    unknown = sorted(str(key) for key in template if key not in TEMPLATE_KEYS)
    if unknown:
        raise ValueError(
            f"Unknown template keys: {', '.join(unknown)}. Valid keys: "
            f"{', '.join(sorted(TEMPLATE_KEYS))}"
        )
    for key in ("experiments_dir", "geog_dir"):
        value = template.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"The template needs {key}, a path, got {value!r}")
    for key in _COUNT_KEYS:
        if key in template and not _positive_integer(template[key]):
            raise ValueError(
                f"The template's {key} must be a positive integer, got "
                f"{template[key]!r}"
            )
    if not isinstance(template.get("input_data", {}), dict):
        raise ValueError("The template's input_data must be a dict")
    return dict(template)


def output_interval(prompt: str) -> int | None:
    """Return the hours between the outputs a prompt asks for, if it says.

    Parameters
    ----------
    prompt : str
        The prompt

    Returns
    -------
    int or None
        The hours, as "hourly output" gives 1 and "output every 3 hours" 3,
        or None if the prompt says none, or says 0
    """
    # The first the prompt says, wherever it is in the list
    matches = [m for m in (p.search(prompt) for p in _INTERVALS) if m is not None]
    if not matches:
        return None
    match = min(matches, key=lambda m: m.start())
    hours = int(match.group(1)) if match.lastindex and match.group(1) else 1
    return hours or None


def ranks_for(
    cells: int, cells_per_rank: int, cores_per_node: int | None
) -> dict[str, int]:
    """Return the MPI ranks of a mesh's forecast and conditions.

    The forecast gets a rank for each ``cells_per_rank`` cells, rounded up.
    With a node's cores, that is rounded up to whole nodes, at least one,
    since a node's cores it leaves out are not used by anything else, but to
    no more than a rank for each ``MIN_CELLS_PER_RANK`` cells, so a coarse
    mesh is not spread too thin. That limit, above a node, is rounded down to
    whole nodes, and below one is the forecast's ranks. Without a node's
    cores, the forecast gets the ranks ``cells_per_rank`` gives. The initial
    and boundary conditions get as many, up to a node.

    Parameters
    ----------
    cells : int
        The mesh's cells
    cells_per_rank : int
        The forecast's cells a rank
    cores_per_node : int or None
        The cores of a node of the ``mpi`` resource, or None if the ranks are
        not rounded to nodes

    Returns
    -------
    dict
        ``forecast_ranks``, ``ics_ranks`` and ``lbcs_ranks``
    """
    forecast = max(1, math.ceil(cells / cells_per_rank))
    conditions = forecast
    if cores_per_node is not None:
        nodes = math.ceil(forecast / cores_per_node)
        most = max(1, cells // MIN_CELLS_PER_RANK)
        if most >= cores_per_node:
            most = most // cores_per_node * cores_per_node
        forecast = min(nodes * cores_per_node, most)
        conditions = min(forecast, cores_per_node)
    return {
        "forecast_ranks": forecast,
        "ics_ranks": conditions,
        "lbcs_ranks": conditions,
    }


def spec_of(
    prompt: str,
    template: dict[str, Any],
    mesh: dict[str, Any],
    data: dict[str, Any],
    cells: int,
    experiment: str,
    upp: bool,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Return an experiment's spec, and what the template gave it, with why.

    Parameters
    ----------
    prompt : str
        The prompt, which the output interval is read from
    template : dict
        The checked template
    mesh : dict
        The mesh request the mesh agent made from the prompt, with ``plot``
    data : dict
        The input data agent's ``input_data_request_from_prompt()`` result
    cells : int
        The mesh's cells
    experiment : str
        The experiment's directory
    upp : bool
        Whether the experiment agent has a UPP agent, so ``upp_ranks`` is the
        spec's

    Returns
    -------
    tuple
        The spec, as ``run_experiment()`` takes it, and the keys the template
        or a default gave it, by key, with why

    Raises
    ------
    ValueError
        If the prompt asks for more than one cycle, or no forecast length and
        the template gives none.
    """
    request = data["request"]
    made_up = data.get("defaults", {})
    defaults: dict[str, str] = {}
    if "yyyymmddhh" not in request:
        raise ValueError(
            "The prompt asks for runs of several cycles, from "
            f"{request.get('first_cycle')} to {request.get('last_cycle')}, and an "
            "experiment runs one. Ask for one start time"
        )
    length = request.get("forecast_length")
    if length is None:
        if "length_hours" not in template:
            raise ValueError(
                "The prompt does not say how long the forecast is, and the "
                "template gives no length_hours. Say it in the prompt, such as "
                "'a 48 hour forecast'"
            )
        length = template["length_hours"]
        defaults["length_hours"] = "the template's, since the prompt does not say"
    input_data = dict(template.get("input_data", {}))
    input_data.update({key: request[key] for key in INPUT_DATA_KEYS if key in request})
    spec: dict[str, Any] = {
        "experiment": experiment,
        "cycle": request["yyyymmddhh"],
        "mesh": mesh,
        "input_data": input_data,
        "geog_dir": template["geog_dir"],
        "length_hours": length,
    }
    # The boundary conditions' interval the prompt says, or else the template's
    interval = request.get("lbc_interval_hours")
    if "lbc_interval_hours" in template and (
        interval is None or "lbc_interval_hours" in made_up
    ):
        interval = template["lbc_interval_hours"]
        defaults["lbc_interval_hours"] = "the template's, since the prompt does not say"
    if interval is not None:
        spec["lbc_interval_hours"] = interval
    hours = output_interval(prompt)
    for key in ("history_interval_hours", "diagnostics_interval_hours"):
        if hours is not None:
            spec[key] = hours
        elif key in template:
            spec[key] = template[key]
            defaults[key] = "the template's, since the prompt does not say"
    for key in ("time_step", "physics_suite", "mpassit_ranks"):
        if key in template:
            spec[key] = template[key]
            defaults[key] = "the template's"
    if upp and "upp_ranks" in template:
        spec["upp_ranks"] = template["upp_ranks"]
        defaults["upp_ranks"] = "the template's"
    per_rank = template.get("cells_per_rank", DEFAULT_CELLS_PER_RANK)
    per_node = template.get("cores_per_node")
    spec.update(ranks_for(cells, per_rank, per_node))
    nodes = (
        f", rounded up to whole nodes of {per_node} cores, at most one rank for "
        f"each {MIN_CELLS_PER_RANK} cells"
        if per_node
        else ""
    )
    defaults["forecast_ranks"] = (
        f"for the mesh's {cells} cells, {per_rank} a rank{nodes}"
    )
    up_to = f", up to a node of {per_node} cores" if per_node else ""
    for key in ("ics_ranks", "lbcs_ranks"):
        defaults[key] = f"the forecast's{up_to}"
    return spec, defaults
