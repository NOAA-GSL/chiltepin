# SPDX-License-Identifier: Apache-2.0
"""Reading an input data request from a prompt, with an LLM.

The model answers with an ``InputDataAnswer``: the source, product and what
the run needs, and when the run starts, as a short phrase of the day, such as
"yesterday" or "last tuesday", an hour and a time zone. It does not compute dates,
which ``_answer.request_of()`` does from the agent's current time. This module
imports pydantic, of the ``llm`` extra, so it runs where prompts are read, on
the ``service`` resource.
"""

import datetime as dt
from typing import Any, Dict, Literal, Optional, Tuple

from pydantic import BaseModel, Field, field_validator

from chiltepin.agents import _llm
from chiltepin.agents.data import _answer, _catalog

CATALOG = _catalog.load()
# How long the model may take to answer, in seconds. A small model on a CPU,
# reading these instructions for the first time, takes minutes.
TIMEOUT = 300


class InputDataAnswer(BaseModel):
    """The input data a model run needs, as a prompt describes it."""

    source: Optional[str] = Field(
        None,
        description="The model the data comes from: "
        + ", ".join(CATALOG)
        + ". Null if the prompt names none, for GFS.",
    )
    grid: Optional[str] = Field(
        None,
        description="The source's grid or product, as listed, if the prompt "
        "names one, such as 1p00 for 'one degree GFS'. Otherwise null.",
    )
    ics_or_lbcs: Optional[Literal["ics", "lbcs", "both"]] = Field(
        None,
        description="'ics' for only initial conditions, as a global run needs; "
        "'both' for initial and boundary conditions, as a limited-area or "
        "regional run needs; 'lbcs' for only boundary conditions. Null if the "
        "prompt does not say which, or whether the run is global or "
        "limited-area.",
    )
    forecast_length: Optional[int] = Field(
        None, ge=1, description="The run's length in hours, such as 48 for '2 days'."
    )
    lbc_interval_hours: Optional[int] = Field(
        None,
        ge=1,
        description="Hours between boundary conditions, if the prompt says, "
        "such as 3 for 'boundaries every 3 hours'. Otherwise null.",
    )
    time_offset_hours: Optional[int] = Field(
        None,
        ge=0,
        description="How many hours before the run's start the source's cycle "
        "is, if the prompt says, such as 6 for 'from the cycle 6 hours "
        "earlier'. Otherwise null.",
    )
    start_day: str = Field(
        description="The day the run starts, copied from the request in one of "
        "these forms: 'today', 'yesterday', 'tomorrow', 'N days ago', 'in N "
        "days', a date as YYYY-MM-DD, or 'last', 'this' or 'next' and a "
        "weekday, such as 'last tuesday'. For several runs, the first's."
    )
    start_hour: Optional[int] = Field(
        None,
        ge=0,
        le=23,
        description="The hour of the day the run starts, 0 to 23, in the time "
        "zone: 12 for '12Z', 'noon' or '12 UTC', 18 for '6 pm'. Null if the "
        "request does not say.",
    )
    timezone: Optional[str] = Field(
        None,
        description="The IANA name of the time zone the request gives the time "
        "in, such as America/Denver for 'Mountain time' or 'MDT'. Null for UTC, "
        "'Z' or none named.",
    )
    last_day: Optional[str] = Field(
        None,
        description="For several runs, such as 'every day from June 1 to June "
        "3', the day the last starts, in the same forms. Null for one run.",
    )
    last_hour: Optional[int] = Field(
        None,
        ge=0,
        le=23,
        description="For several runs, the hour the last starts. Null for one run.",
    )
    cycle_frequency_hours: Optional[int] = Field(
        None,
        ge=1,
        description="For several runs, the hours between them, such as 12 for "
        "'twice a day'. Null for one run.",
    )

    @field_validator("start_day", "last_day")
    @classmethod
    def check_day(cls, value: Optional[str]) -> Optional[str]:
        # The forms are checked here, so a model that writes another is told
        if value is not None:
            _answer.day_of(value, dt.date(2000, 1, 1))
        return value

    @field_validator("source")
    @classmethod
    def check_source(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        for name in CATALOG:
            if name.lower() == value.strip().lower():
                return name
        raise ValueError(f"source must be one of {', '.join(CATALOG)}, not {value!r}")


def system_prompt() -> str:
    """Return the instructions the model reads a prompt with."""
    sources = []
    for name, source in CATALOG.items():
        grids = "; ".join(
            f"{grid}: {spec['description']}" for grid, spec in source["grids"].items()
        )
        sources.append(
            f"- {name}, {source['description']}. Its grids or products are "
            f"{grids}. The default is {source['default_grid']}."
        )
    return (
        "You read a request for the data to initialize a weather model run, and "
        "fill in what it asks for. Fill in only what the request says, and "
        "leave the rest null, since defaults are chosen for you.\n\n"
        "The sources:\n" + "\n".join(sources) + "\n\n"
        "When the run starts: never compute a date. Copy the day the request "
        "names into start_day, as 'yesterday', '2 days ago', 'last tuesday' or a "
        "date as YYYY-MM-DD, and the hour into start_hour, in the time zone the "
        "request gives it in. '12Z' and '12 UTC' are hour 12 with no time zone. "
        "For several runs, such as 'every 12 hours from June 1 to June 3', give "
        "the first's day and hour, the last's, and the hours between them.\n\n"
        "A global run needs only initial conditions, 'ics'. A limited-area or "
        "regional run, or one that asks for boundary conditions, needs 'both'."
    )


def read(
    prompt: str,
    model: str,
    reasoning_effort: Optional[str] = None,
    correction: Optional[Tuple[Dict[str, Any], str]] = None,
) -> Dict[str, Any]:
    """Return the model's reading of a prompt, as a dict of ``InputDataAnswer``.

    ``correction`` is an earlier answer, as a dict, and why it could not be
    used, which the model is told so it can answer again.

    Raises
    ------
    RuntimeError
        As ``chiltepin.agents._llm.ask()`` raises.
    """
    earlier = None
    if correction is not None:
        earlier = (InputDataAnswer.model_validate(correction[0]), correction[1])
    answer = _llm.ask(
        system_prompt(),
        prompt,
        InputDataAnswer,
        model,
        timeout=TIMEOUT,
        reasoning_effort=reasoning_effort,
        correction=earlier,
        fix="with values that fix this",
    )
    return answer.model_dump(mode="json")
