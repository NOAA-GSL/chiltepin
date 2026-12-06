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
    assert list(behavior.catalog) == ["GFS"]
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
