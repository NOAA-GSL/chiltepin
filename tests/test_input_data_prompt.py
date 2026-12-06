# SPDX-License-Identifier: Apache-2.0
"""Tests of reading an input data request from a prompt, with the model stood in."""

import json

import litellm
import pytest
from pydantic import ValidationError

from chiltepin.agents import _llm
from chiltepin.agents.data import _prompt as P


def tool_call(arguments):
    """Return a litellm response calling the InputDataAnswer tool."""
    return litellm.ModelResponse(
        choices=[
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "InputDataAnswer",
                                "arguments": json.dumps(arguments),
                            },
                        }
                    ],
                },
            }
        ]
    )


@pytest.fixture
def model(monkeypatch):
    """Replace litellm's completion with a model that gives ``answers`` in turn."""

    class Fake:
        answers = []
        calls = []

        def completion(self, **kwargs):
            self.calls.append(kwargs)
            answer = self.answers.pop(0)
            if isinstance(answer, Exception):
                raise answer
            return tool_call(answer)

    fake = Fake()
    monkeypatch.setattr(litellm, "completion", fake.completion)
    monkeypatch.setattr(_llm.time, "sleep", lambda seconds: None)
    return fake


YESTERDAY_AT_12 = {"start_day": "yesterday", "start_hour": 12}


def test_an_answer_names_the_day_in_one_of_its_forms():
    answer = P.InputDataAnswer.model_validate(YESTERDAY_AT_12)
    assert answer.start_day == "yesterday" and answer.last_day is None
    answer = P.InputDataAnswer.model_validate(
        {**YESTERDAY_AT_12, "last_day": "2024-06-03"}
    )
    assert answer.last_day == "2024-06-03"
    # Another form is sent back to the model, with the forms it may use
    for field in ("start_day", "last_day"):
        with pytest.raises(ValidationError, match="is not a day. A day is 'today'"):
            P.InputDataAnswer.model_validate({**YESTERDAY_AT_12, field: "June 1st"})
    with pytest.raises(ValidationError, match="start_day"):
        P.InputDataAnswer.model_validate({"start_hour": 12})
    with pytest.raises(ValidationError, match="less than or equal to 23"):
        P.InputDataAnswer.model_validate({**YESTERDAY_AT_12, "start_hour": 24})


def test_an_answer_s_source_is_one_of_the_catalog_s():
    answer = P.InputDataAnswer.model_validate({"source": " hrrr", **YESTERDAY_AT_12})
    assert answer.source == "HRRR"
    # A model may say null, which is no source
    answer = P.InputDataAnswer.model_validate({"source": None, **YESTERDAY_AT_12})
    assert answer.source is None
    with pytest.raises(ValidationError, match="source must be one of GFS, HRRR, RAP"):
        P.InputDataAnswer.model_validate({"source": "ECMWF", **YESTERDAY_AT_12})


def test_the_system_prompt_lists_the_sources_and_says_not_to_compute_dates():
    text = P.system_prompt()
    for name in ("GFS", "HRRR", "RAP", "1p00", "wrfprs", "awip32"):
        assert name in text
    assert "never compute a date" in text
    assert "The default is 0p25" in text


def test_a_prompt_is_read_into_an_answer(model):
    model.answers = [{"source": "RAP", "forecast_length": 24, **YESTERDAY_AT_12}]
    answer = P.read("24 hours of RAP from yesterday at 12Z", "bedrock/m", "none")
    assert answer["source"] == "RAP" and answer["forecast_length"] == 24
    assert (answer["start_day"], answer["start_hour"]) == ("yesterday", 12)
    assert answer["timezone"] is None and answer["last_day"] is None
    (call,) = model.calls
    assert call["model"] == "bedrock/m" and call["reasoning_effort"] == "none"
    assert call["timeout"] == P.TIMEOUT
    assert call["tool_choice"]["function"]["name"] == "InputDataAnswer"
    assert call["messages"][0] == {"role": "system", "content": P.system_prompt()}


def test_the_model_is_told_why_an_answer_could_not_be_used(model):
    earlier = {"source": "RAP", "forecast_length": 24, **YESTERDAY_AT_12}
    model.answers = [{**earlier, "time_offset_hours": 3}]
    answer = P.read("RAP", "m", correction=(earlier, "RAP from 12Z ends at hour 21"))
    assert answer["time_offset_hours"] == 3
    messages = model.calls[0]["messages"]
    assert json.loads(messages[2]["content"])["source"] == "RAP"
    assert messages[3]["content"] == (
        "That answer could not be used: RAP from 12Z ends at hour 21. Answer "
        "again with values that fix this."
    )


def test_a_model_that_fails_is_reported(model):
    model.answers = [litellm.APIConnectionError("no route", "ollama", "m")]
    with pytest.raises(RuntimeError, match="The LLM request failed"):
        P.read("GFS", "m")
