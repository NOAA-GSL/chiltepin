# SPDX-License-Identifier: Apache-2.0
"""Tests of the input data agent's actions, with its task stood in."""

import datetime as dt
from concurrent.futures import Future
from unittest.mock import Mock

import pytest

import chiltepin
from chiltepin.agents.data import InputDataAgent, _http
from chiltepin.agents.data import input_data as module
from chiltepin.agents.data.input_data import _InputDataBehavior

NOW = dt.datetime(2024, 6, 5, 12, tzinfo=dt.timezone.utc)
REQUEST = {
    "yyyymmddhh": "2024060112",
    "ics_or_lbcs": "both",
    "forecast_length": 12,
    "lbc_interval_hours": 6,
    "grid": "1p00",
    "output_path": "/stage",
}


def done_future(result=None, error=None):
    future = Future()
    if error is None:
        future.set_result(result)
    else:
        future.set_exception(error)
    return future


@pytest.fixture
def behavior(monkeypatch):
    monkeypatch.setattr(_InputDataBehavior, "_now", staticmethod(lambda: NOW))
    monkeypatch.setattr(
        _InputDataBehavior, "_configured_resources", staticmethod(lambda: {"service"})
    )
    return _InputDataBehavior()


def stand_in_stores(monkeypatch, behavior, answers=None, error=None):
    """Replace the task asking the stores, answering each file in turn."""

    def find(candidates, timeout, user_agent, connections, **kwargs):
        if error is not None:
            return done_future(error=error)
        if answers is not None:
            return done_future(answers)
        return done_future(
            [
                {**options[0], "size": 100 + number, "etag": None}
                for number, options in enumerate(candidates)
            ]
        )

    task = Mock(side_effect=find)
    monkeypatch.setattr(behavior, "_find_files", task)
    return task


def test_the_agent_is_exported():
    import chiltepin.agents.data as data

    assert data.__all__ == ["InputDataAgent"]
    assert data.InputDataAgent is InputDataAgent
    assert InputDataAgent.__name__ == "InputDataAgent"


def test_the_behavior_s_settings(behavior):
    assert behavior.connections == 4 and behavior.timeout_seconds == 60.0
    assert list(behavior.catalog) == ["GFS", "HRRR", "RAP"]
    assert behavior.user_agent == (
        f"chiltepin/{chiltepin.__version__} (+https://github.com/NOAA-GSL/chiltepin)"
    )
    other = _InputDataBehavior(connections=1, timeout_seconds=5)
    assert other.connections == 1 and other.timeout_seconds == 5.0


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"connections": 0}, "connections must be a whole number from 1 to 32"),
        ({"connections": 33}, "connections must be"),
        ({"connections": True}, "connections must be"),
        ({"connections": 2.0}, "connections must be"),
        ({"timeout_seconds": 0}, "timeout_seconds must be a positive number"),
        ({"timeout_seconds": True}, "timeout_seconds must be"),
        ({"timeout_seconds": "60"}, "timeout_seconds must be"),
    ],
)
def test_invalid_settings_are_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _InputDataBehavior(**kwargs)


def test_now_is_utc():
    now = _InputDataBehavior._now()
    assert now.tzinfo is dt.timezone.utc
    assert abs(now - dt.datetime.now(dt.timezone.utc)) < dt.timedelta(minutes=1)


async def test_a_request_is_resolved_without_asking_the_stores(monkeypatch, behavior):
    task = stand_in_stores(monkeypatch, behavior)
    result = await behavior.resolve_input_data(REQUEST, check=False)
    task.assert_not_called()
    assert result["grid"] == "1p00"
    files = result["cycles"][0]["files"]
    assert [f["forecast_hour"] for f in files] == [0, 6, 12]
    assert "store" not in files[0] and "complete" not in result


async def test_the_stores_are_asked_on_service(monkeypatch, behavior):
    task = stand_in_stores(monkeypatch, behavior)
    result = await behavior.resolve_input_data(REQUEST)
    ((candidates, timeout, user_agent, connections), kwargs) = task.call_args
    assert kwargs == {"executor": ["service"]}
    assert (timeout, user_agent, connections) == (
        60.0,
        behavior.user_agent,
        4,
    )
    assert [[c["store"] for c in options] for options in candidates] == [
        ["aws", "nomads"]
    ] * 3
    files = result["cycles"][0]["files"]
    assert [(f["store"], f["size"]) for f in files] == [
        ("aws", 100),
        ("aws", 101),
        ("aws", 102),
    ]
    assert files[0]["url"] == files[0]["candidates"][0]["url"]
    assert (result["files"], result["bytes"]) == (3, 303)
    assert result["unavailable"] == [] and result["complete"] is True


async def test_files_no_store_has_are_listed(monkeypatch, behavior):
    found = {"store": "aws", "url": "https://aws/f0", "size": None, "etag": None}
    lost = {"missing": ["aws"], "errors": {"nomads": "HTTP 503 Busy"}}
    stand_in_stores(monkeypatch, behavior, answers=[found, lost, lost])
    result = await behavior.resolve_input_data(REQUEST)
    # A size a store does not say counts as nothing
    assert (result["files"], result["bytes"], result["complete"]) == (3, 0, False)
    assert result["unavailable"] == [
        {
            "path": "/stage/2024060112/lbcs/gfs.t12z.pgrb2.1p00.f006",
            "missing": ["aws"],
            "errors": {"nomads": "HTTP 503 Busy"},
        },
        {
            "path": "/stage/2024060112/lbcs/gfs.t12z.pgrb2.1p00.f012",
            "missing": ["aws"],
            "errors": {"nomads": "HTTP 503 Busy"},
        },
    ]
    assert result["cycles"][0]["files"][1]["missing"] == ["aws"]


async def test_stores_that_cannot_be_asked_fail_the_request(monkeypatch, behavior):
    stand_in_stores(monkeypatch, behavior, error=OSError("worker lost"))
    with pytest.raises(RuntimeError, match="Asking the stores for the files failed"):
        await behavior.resolve_input_data(REQUEST)


async def test_asking_the_stores_needs_service(monkeypatch, behavior):
    task = stand_in_stores(monkeypatch, behavior)
    monkeypatch.setattr(
        _InputDataBehavior, "_configured_resources", staticmethod(lambda: {"compute"})
    )
    with pytest.raises(RuntimeError, match="needs the resource 'service'"):
        await behavior.resolve_input_data(REQUEST)
    task.assert_not_called()
    # A plan alone needs no resource
    assert (await behavior.resolve_input_data(REQUEST, check=False))["cycles"]


async def test_without_a_workflow_the_resources_are_not_checked(monkeypatch):
    # No workflow is loaded in the tests, so the check is skipped
    logger = Mock()
    monkeypatch.setattr(module, "logger", logger)
    assert _InputDataBehavior._configured_resources() is None
    assert "No workflow is loaded" in logger.warning.call_args.args[0]
    _InputDataBehavior()._require_resources("Anything", "service")


async def test_invalid_requests_are_refused_before_the_stores(monkeypatch, behavior):
    task = stand_in_stores(monkeypatch, behavior)
    with pytest.raises(ValueError, match="needs ics_or_lbcs"):
        await behavior.resolve_input_data({**REQUEST, "ics_or_lbcs": None})
    with pytest.raises(ValueError, match="check must be True or False"):
        await behavior.resolve_input_data(REQUEST, check="yes")
    task.assert_not_called()


def test_the_task_finds_the_files_as_the_http_module_does(monkeypatch, behavior):
    find = Mock(return_value=["found"])
    monkeypatch.setattr(_http, "find", find)
    result = _InputDataBehavior._find_files.func(
        behavior, [[{"store": "a"}]], 5.0, "x", 2
    )
    assert result == ["found"]
    find.assert_called_once_with([[{"store": "a"}]], 5.0, "x", 2)


# Fetching, with both tasks stood in


def stand_in_staging(monkeypatch, behavior, statuses=None, error=None):
    """Replace the staging task, answering each file with a status in turn."""
    calls = []

    def stage(cycles, header, overwrite, timeout, user_agent, connections, **kwargs):
        calls.append(
            (cycles, header, overwrite, timeout, user_agent, connections, kwargs)
        )
        if error is not None:
            return done_future(error=error)
        wanted = list(statuses or [])
        runs = []
        for cycle in cycles:
            files = []
            for file in cycle["files"]:
                status = wanted.pop(0) if wanted else "downloaded"
                if status == "failed":
                    files.append(
                        {
                            "status": "failed",
                            "errors": {"aws": "HTTP 401 No"},
                            "bytes": 7,
                        }
                    )
                else:
                    files.append(
                        {
                            "status": status,
                            "store": "aws",
                            "url": f"https://aws/{file['name']}",
                            "size": 100,
                            "md5": "m",
                            "bytes": 0 if status == "reused" else 100,
                        }
                    )
            directory = cycle["files"][0]["path"].rsplit("/", 2)[0]
            runs.append({"manifest": f"{directory}/input_data.json", "files": files})
        return done_future(runs)

    monkeypatch.setattr(behavior, "_stage_files", Mock(side_effect=stage))
    return calls


async def test_a_request_s_files_are_staged_on_service(monkeypatch, behavior):
    stand_in_stores(monkeypatch, behavior)
    calls = stand_in_staging(monkeypatch, behavior, ["downloaded", "reused"])
    result = await behavior.fetch_input_data(REQUEST)
    ((cycles, header, overwrite, timeout, user_agent, connections, kwargs),) = calls
    assert kwargs == {"executor": ["service"]} and overwrite is False
    assert (timeout, user_agent, connections) == (60.0, behavior.user_agent, 4)
    # The manifests record the request as checked, not its counts
    assert header["grid"] == "1p00" and "cycles" not in header and "files" not in header
    # The stores' answers went along to the staging
    assert cycles[0]["files"][0]["size"] == 100
    (cycle,) = result["cycles"]
    assert cycle["manifest"] == "/stage/2024060112/input_data.json"
    first = cycle["files"][0]
    assert {key: first[key] for key in ("status", "store", "url", "size", "md5")} == {
        "status": "downloaded",
        "store": "aws",
        "url": "https://aws/gfs.t12z.pgrb2.1p00.f000",
        "size": 100,
        "md5": "m",
    }
    assert "etag" not in first and "bytes" not in first
    assert [file["status"] for file in cycle["files"]] == [
        "downloaded",
        "reused",
        "downloaded",
    ]
    assert (result["downloaded"], result["copied"], result["reused"]) == (2, 0, 1)
    assert result["bytes_staged"] == 200
    assert result["complete"] is True and result["unavailable"] == []


async def test_staging_again_from_scratch(monkeypatch, behavior):
    stand_in_stores(monkeypatch, behavior)
    calls = stand_in_staging(monkeypatch, behavior)
    await behavior.fetch_input_data(REQUEST, overwrite=True)
    assert calls[0][2] is True


async def test_files_that_cannot_be_staged_fail_the_request(monkeypatch, behavior):
    stand_in_stores(monkeypatch, behavior)
    stand_in_staging(monkeypatch, behavior, ["downloaded", "failed", "failed"])
    with pytest.raises(RuntimeError) as info:
        await behavior.fetch_input_data(REQUEST)
    message = str(info.value)
    assert message.startswith("2 of 3 files could not be staged (")
    assert "gfs.t12z.pgrb2.1p00.f006: aws: HTTP 401 No" in message
    assert "The others are staged" in message
    assert "/stage/2024060112/input_data.json" in message
    assert "Ask again to stage only what is missing" in message


async def test_the_manifests_of_the_runs_that_failed_are_named(monkeypatch, behavior):
    stand_in_stores(monkeypatch, behavior)
    # Five runs of one file each, the last four failing
    stand_in_staging(monkeypatch, behavior, ["downloaded"] + ["failed"] * 4)
    request = {key: value for key, value in REQUEST.items() if key != "yyyymmddhh"}
    request.update(
        ics_or_lbcs="ics",
        first_cycle="2024060100",
        last_cycle="2024060200",
        cycle_frequency_hours=6,
    )
    with pytest.raises(RuntimeError) as info:
        await behavior.fetch_input_data(request)
    message = str(info.value)
    assert "/stage/2024060100/input_data.json" not in message
    assert (
        "/stage/2024060106/input_data.json, /stage/2024060112/input_data.json, "
        "/stage/2024060118/input_data.json, ..." in message
    )


async def test_many_files_that_cannot_be_staged_are_counted(monkeypatch, behavior):
    stand_in_stores(monkeypatch, behavior)
    stand_in_staging(monkeypatch, behavior, ["failed"] * 5)
    request = {**REQUEST, "forecast_length": 24}
    with pytest.raises(RuntimeError, match=r"5 of 5 files .*, and 2 more\)"):
        await behavior.fetch_input_data(request)


async def test_an_incomplete_request_may_be_allowed(monkeypatch, behavior):
    stand_in_stores(monkeypatch, behavior)
    stand_in_staging(monkeypatch, behavior, ["downloaded", "failed", "downloaded"])
    result = await behavior.fetch_input_data(REQUEST, allow_incomplete=True)
    assert result["complete"] is False
    assert result["unavailable"] == [
        {
            "path": "/stage/2024060112/lbcs/gfs.t12z.pgrb2.1p00.f006",
            "errors": {"aws": "HTTP 401 No"},
        }
    ]
    failed = result["cycles"][0]["files"][1]
    assert failed["status"] == "failed" and "store" not in failed
    assert result["bytes_staged"] == 207


async def test_staging_that_cannot_run_fails_the_request(monkeypatch, behavior):
    stand_in_stores(monkeypatch, behavior)
    stand_in_staging(monkeypatch, behavior, error=OSError("worker lost"))
    with pytest.raises(RuntimeError, match="Staging the files failed: worker lost"):
        await behavior.fetch_input_data(REQUEST)


async def test_fetching_needs_service_and_checks_its_arguments(monkeypatch, behavior):
    finding = stand_in_stores(monkeypatch, behavior)
    calls = stand_in_staging(monkeypatch, behavior)
    for name in ("overwrite", "allow_incomplete"):
        with pytest.raises(ValueError, match=f"{name} must be True or False"):
            await behavior.fetch_input_data(REQUEST, **{name: "yes"})
    with pytest.raises(ValueError, match="needs output_path"):
        await behavior.fetch_input_data({**REQUEST, "output_path": None})
    monkeypatch.setattr(
        _InputDataBehavior, "_configured_resources", staticmethod(lambda: set())
    )
    with pytest.raises(RuntimeError, match="Fetching input data needs the resource"):
        await behavior.fetch_input_data(REQUEST)
    finding.assert_not_called()
    assert calls == []


def test_the_task_stages_as_the_stage_module_does(monkeypatch, behavior):
    stage = Mock(return_value=["staged"])
    monkeypatch.setattr(module._stage, "stage", stage)
    result = _InputDataBehavior._stage_files.func(
        behavior, [{"cycle": "c"}], {"h": 1}, True, 5.0, "x", 2
    )
    assert result == ["staged"]
    stage.assert_called_once_with([{"cycle": "c"}], {"h": 1}, True, 5.0, "x", 2)


# Prompts, with the task that reads them stood in


def answer_of(**fields):
    """Return a model's answer, as the task returns it, with the rest null."""
    answer = {
        key: None
        for key in (
            "source",
            "grid",
            "ics_or_lbcs",
            "forecast_length",
            "lbc_interval_hours",
            "time_offset_hours",
            "timezone",
            "last_day",
            "last_hour",
            "cycle_frequency_hours",
        )
    }
    return {**answer, "start_day": "yesterday", "start_hour": 12, **fields}


def stand_in_model(monkeypatch, behavior, *answers):
    """Replace the task reading prompts, giving each answer in turn."""
    calls = []
    left = list(answers)

    def read(prompt, model, reasoning_effort, correction=None, **kwargs):
        calls.append((prompt, model, reasoning_effort, correction, kwargs))
        answer = left.pop(0)
        if isinstance(answer, BaseException):
            return done_future(error=answer)
        if "error" in answer:
            return done_future(answer)
        return done_future({"answer": answer})

    monkeypatch.setattr(behavior, "_read_prompt", Mock(side_effect=read))
    return calls


PROMPT = {"prompt": "GFS for yesterday at 12Z", "model": "bedrock/m"}


async def test_a_prompt_is_made_into_a_request(monkeypatch, behavior):
    calls = stand_in_model(
        monkeypatch, behavior, answer_of(grid="1p00", forecast_length=24)
    )
    result = await behavior.input_data_request_from_prompt(
        "GFS for yesterday at 12Z", "bedrock/m", reasoning_effort="none"
    )
    # NOW is 2024-06-05 12Z, so yesterday at 12Z is 2024060412
    assert result["request"] == {
        "grid": "1p00",
        "forecast_length": 24,
        "yyyymmddhh": "2024060412",
        "ics_or_lbcs": "both",
        "lbc_interval_hours": 6,
    }
    assert set(result["defaults"]) == {"ics_or_lbcs", "lbc_interval_hours"}
    ((prompt, model, effort, correction, kwargs),) = calls
    assert (prompt, model, effort, correction) == (
        "GFS for yesterday at 12Z",
        "bedrock/m",
        "none",
        None,
    )
    assert kwargs == {"executor": ["service"]}


async def test_a_request_that_cannot_be_made_is_told_to_the_model(
    monkeypatch, behavior
):
    wrong = answer_of(source="RAP", ics_or_lbcs="lbcs", forecast_length=24)
    fixed = {**wrong, "time_offset_hours": 3, "lbc_interval_hours": 3}
    calls = stand_in_model(monkeypatch, behavior, wrong, fixed)
    result = await behavior.input_data_request_from_prompt("24 h of RAP", "m")
    assert result["request"]["time_offset_hours"] == 3
    earlier, reason = calls[1][3]
    assert earlier == wrong
    assert "its forecasts from 12Z end at hour 21" in reason


async def test_a_prompt_that_stays_wrong_is_refused(monkeypatch, behavior):
    future = answer_of(ics_or_lbcs="ics", start_day="tomorrow", start_hour=0)
    stand_in_model(monkeypatch, behavior, future, future)
    with pytest.raises(ValueError) as info:
        await behavior.input_data_request_from_prompt("tomorrow", "m")
    assert str(info.value) == (
        "The prompt cannot be made into a request: The GFS cycle 2024060600 "
        "has not run yet."
    )
    # A time zone that is not one is told to the model too
    bad = answer_of(
        ics_or_lbcs="ics",
        start_hour=6,
        timezone="Mountain",
    )
    stand_in_model(monkeypatch, behavior, bad, bad)
    with pytest.raises(ValueError, match="'Mountain' is not a time zone"):
        await behavior.input_data_request_from_prompt("6 am Mountain", "m")


async def test_both_reasons_are_given_when_both_answers_fail(monkeypatch, behavior):
    future = answer_of(ics_or_lbcs="ics", start_day="tomorrow")
    odd = answer_of(ics_or_lbcs="ics", start_hour=9)
    stand_in_model(monkeypatch, behavior, future, odd)
    with pytest.raises(ValueError) as info:
        await behavior.input_data_request_from_prompt("tomorrow", "m")
    assert str(info.value) == (
        "The prompt cannot be made into a request: GFS runs at 00Z, 06Z, 12Z, "
        "18Z, so it has no cycle at 2024060409. The first answer: The GFS cycle "
        "2024060612 has not run yet"
    )


async def test_a_corrected_answer_is_reported(monkeypatch, behavior):
    future = answer_of(ics_or_lbcs="ics", start_day="tomorrow")
    today = answer_of(ics_or_lbcs="ics", start_day="today", start_hour=0)
    stand_in_model(monkeypatch, behavior, future, today)
    result = await behavior.input_data_request_from_prompt("tomorrow", "m")
    assert result["request"]["yyyymmddhh"] == "2024060500"
    assert result["corrected"] == "The GFS cycle 2024060612 has not run yet"
    # And in a plan, but not in its manifests
    stand_in_model(monkeypatch, behavior, future, today)
    stand_in_stores(monkeypatch, behavior)
    calls = stand_in_staging(monkeypatch, behavior)
    result = await behavior.fetch_input_data({**PROMPT, "output_path": "/stage"})
    assert result["corrected"].startswith("The GFS cycle")
    assert "corrected" not in calls[0][1]


async def test_a_prompt_for_boundaries_without_a_length_is_refused_at_once(
    monkeypatch, behavior
):
    calls = stand_in_model(monkeypatch, behavior, answer_of())
    with pytest.raises(ValueError) as info:
        await behavior.input_data_request_from_prompt("GFS at 12Z yesterday", "m")
    assert str(info.value) == (
        "The prompt cannot be made into a request: it does not say how long the "
        "forecast is, which its boundary conditions need. Say how long, such as '48 hour forecast', or that the "
        "run is global, for initial conditions only"
    )
    # The model is not asked again, which would make a length up
    assert len(calls) == 1


async def test_a_model_that_cannot_be_read_is_reported(monkeypatch, behavior):
    stand_in_model(monkeypatch, behavior, {"error": "The LLM request failed: x"})
    with pytest.raises(RuntimeError, match="Reading the prompt failed: The LLM"):
        await behavior.input_data_request_from_prompt("GFS", "m")
    stand_in_model(monkeypatch, behavior, OSError("worker lost"))
    with pytest.raises(RuntimeError, match="Reading the prompt failed: worker lost"):
        await behavior.input_data_request_from_prompt("GFS", "m")


@pytest.mark.parametrize(
    ("request_", "message"),
    [
        ({"prompt": " ", "model": "m"}, "prompt must be a non-empty string"),
        ({"prompt": 7, "model": "m"}, "prompt must be a non-empty string"),
        ({"prompt": "x" * 4001, "model": "m"}, "4001 characters, more than the 4000"),
        ({"prompt": "GFS"}, "needs model, a litellm model string"),
        ({"prompt": "GFS", "model": "m", "reasoning_effort": 3}, "reasoning_effort"),
        ({"prompt": "GFS", "model": "m", "colour": "red"}, "Unknown request keys"),
    ],
)
async def test_invalid_prompts_are_refused_before_the_model(
    monkeypatch, behavior, request_, message
):
    calls = stand_in_model(monkeypatch, behavior)
    with pytest.raises(ValueError, match=message):
        await behavior.resolve_input_data({**request_, "output_path": "/stage"})
    assert calls == []


async def test_reading_a_prompt_needs_service(monkeypatch, behavior):
    calls = stand_in_model(monkeypatch, behavior)
    monkeypatch.setattr(
        _InputDataBehavior, "_configured_resources", staticmethod(lambda: set())
    )
    with pytest.raises(RuntimeError, match="Reading a prompt needs the resource"):
        await behavior.input_data_request_from_prompt("GFS", "m")
    assert calls == []


async def test_a_request_with_a_prompt_is_resolved(monkeypatch, behavior):
    stand_in_model(monkeypatch, behavior, answer_of(grid="1p00", ics_or_lbcs="ics"))
    stand_in_stores(monkeypatch, behavior)
    # The caller's keys replace the model's
    result = await behavior.resolve_input_data(
        {**PROMPT, "output_path": "/stage", "stores": ["aws"]}
    )
    assert result["request"] == {
        "grid": "1p00",
        "ics_or_lbcs": "ics",
        "yyyymmddhh": "2024060412",
        "output_path": "/stage",
        "stores": ["aws"],
    }
    assert result["defaults"] == {}
    assert result["stores"] == ["aws"] and result["complete"] is True
    (file,) = result["cycles"][0]["files"]
    assert file["path"] == "/stage/2024060412/ics/gfs.t12z.pgrb2.1p00.f000"


async def test_a_request_with_a_prompt_is_fetched(monkeypatch, behavior):
    stand_in_model(monkeypatch, behavior, answer_of(grid="1p00", ics_or_lbcs="ics"))
    stand_in_stores(monkeypatch, behavior)
    calls = stand_in_staging(monkeypatch, behavior)
    result = await behavior.fetch_input_data({**PROMPT, "output_path": "/stage"})
    assert result["downloaded"] == 1 and result["request"]["yyyymmddhh"] == "2024060412"
    # The manifests record the request as checked, without the prompt's keys
    header = calls[0][1]
    assert "request" not in header and "defaults" not in header


async def test_a_request_with_a_prompt_needs_its_output_path(monkeypatch, behavior):
    calls = stand_in_model(monkeypatch, behavior)
    with pytest.raises(ValueError, match="needs output_path, the directory"):
        await behavior.resolve_input_data(PROMPT)
    assert calls == []


def test_the_task_reads_the_prompt_with_the_model(monkeypatch, behavior):
    from chiltepin.agents.data import _prompt

    read = Mock(return_value={"source": "GFS"})
    monkeypatch.setattr(_prompt, "read", read)
    task = _InputDataBehavior._read_prompt.func
    assert task(behavior, "GFS", "m", None) == {"answer": {"source": "GFS"}}
    read.assert_called_once_with("GFS", "m", None, None)
    task(behavior, "GFS", "m", "low", [{"a": 1}, "why"])
    assert read.call_args.args == ("GFS", "m", "low", ({"a": 1}, "why"))
    read.side_effect = RuntimeError("The LLM request failed: no")
    assert task(behavior, "GFS", "m", None) == {"error": "The LLM request failed: no"}


def test_the_task_says_the_llm_extra_is_missing(monkeypatch, behavior):
    import sys

    import chiltepin.agents.data as package

    # As if pydantic were not installed, so the module cannot be imported
    monkeypatch.setitem(sys.modules, "chiltepin.agents.data._prompt", None)
    monkeypatch.delattr(package, "_prompt", raising=False)
    result = _InputDataBehavior._read_prompt.func(behavior, "GFS", "m", None)
    assert result["missing"] is True and "Install chiltepin[llm]" in result["error"]
