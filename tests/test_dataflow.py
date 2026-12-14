# SPDX-License-Identifier: Apache-2.0
"""Tests of running a run's steps as data flow."""

import asyncio
import logging

import pytest

from chiltepin.agents._dataflow import Flow
from chiltepin.agents._manifest import Manifest


@pytest.fixture
def events():
    """A logger whose messages are kept, in order."""
    messages = []

    class Keep(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    log = logging.getLogger("test-dataflow")
    log.handlers = [Keep()]
    log.setLevel(logging.INFO)
    log.propagate = False
    return log, messages


def action(name, seconds, trace, fail=False):
    """An action that records when it starts and ends, and returns its arguments."""

    async def run(*args):
        trace.append(f"{name} start")
        await asyncio.sleep(seconds)
        if fail:
            raise ValueError(f"{name} broke")
        trace.append(f"{name} end")
        return {"name": name, "args": list(args)}

    return run


async def test_a_step_starts_as_soon_as_what_it_needs_is_done(events):
    """A feeds B and C, and C feeds D, which starts before B ends."""
    log, _ = events
    trace = []
    flow = Flow(log)
    a = flow.step("A", action("A", 0.01, trace), lambda: (1,))
    b = flow.step("B", action("B", 0.3, trace), lambda a: (a["name"],), needs=[a])
    c = flow.step("C", action("C", 0.01, trace), lambda a: (), needs=[a])
    d = flow.step(
        "D", action("D", 0.01, trace), lambda c, a: (c["name"], a["name"]), needs=[c, a]
    )
    results = await flow.wait()
    assert trace.index("D end") < trace.index("B end")
    assert trace.index("A end") < trace.index("B start")
    assert results["A"] == {"name": "A", "args": [1]}
    assert results["B"]["args"] == ["A"]
    assert results["D"]["args"] == ["C", "A"]
    assert set(results) == {"A", "B", "C", "D"}
    assert all(task.done() for task in (a, b, c, d))
    # Each step's task is named after it, as asyncio's messages show
    assert [task.get_name() for task in (a, b, c, d)] == [
        "step A",
        "step B",
        "step C",
        "step D",
    ]


async def test_the_events_are_logged_and_recorded(events, tmp_path):
    log, messages = events
    manifest = Manifest(tmp_path / "run.json", {})
    flow = Flow(log, manifest)
    first = flow.step("first", action("first", 0.01, []), lambda: ("x",))

    async def reused(*args):
        return {"reused": True}

    flow.step("second", reused, lambda first: (first["name"],), needs=[first])
    await flow.wait()
    assert messages == [
        "second waiting for first",
        'first started: ["x"]',
        "first done",
        'second started: ["first"]',
        "second done, reused",
    ]
    steps = manifest.content["steps"]
    assert steps["second"]["needs"] == ["first"]
    assert steps["second"]["arguments"] == ["first"]
    assert steps["second"]["result"] == {"reused": True}
    assert steps["first"]["state"] == steps["second"]["state"] == "done"


async def test_a_failure_skips_what_needs_it_and_the_rest_runs(events, tmp_path):
    log, messages = events
    trace = []
    manifest = Manifest(tmp_path / "run.json", {})
    flow = Flow(log, manifest)
    mesh = flow.step("mesh", action("mesh", 0.01, trace, fail=True), lambda: ())
    data = flow.step("data", action("data", 0.05, trace), lambda: ())
    static = flow.step(
        "static", action("static", 0.01, trace), lambda m: (), needs=[mesh]
    )
    flow.step("ungrib", action("ungrib", 0.01, trace), lambda d: (), needs=[data])
    flow.step("ics", action("ics", 0.01, trace), lambda s: (), needs=[static])
    with pytest.raises(
        RuntimeError, match="The mesh step failed: ValueError: mesh broke"
    ) as raised:
        await flow.wait()
    assert isinstance(raised.value.__cause__, ValueError)
    # The independent branch ran to its end, and what needed the mesh did not run
    assert "ungrib end" in trace and "static start" not in trace
    steps = manifest.content["steps"]
    assert steps["mesh"] == {
        **steps["mesh"],
        "state": "failed",
        "error": "ValueError: mesh broke",
    }
    assert steps["static"]["state"] == "skipped"
    assert steps["static"]["error"] == "mesh did not finish"
    assert steps["ics"]["state"] == "skipped"
    assert steps["ics"]["error"] == "static did not finish"
    assert steps["ungrib"]["state"] == "done"
    assert "mesh failed: ValueError: mesh broke" in messages
    assert "static skipped, since mesh did not finish" in messages


async def test_the_first_failure_in_time_is_raised(events):
    log, _ = events
    flow = Flow(log)
    flow.step("late", action("late", 0.1, [], fail=True), lambda: ())
    flow.step("early", action("early", 0.01, [], fail=True), lambda: ())
    with pytest.raises(RuntimeError, match="The early step failed"):
        await flow.wait()


async def test_a_cancelled_step_and_what_needs_it_are_recorded(events, tmp_path):
    log, messages = events
    manifest = Manifest(tmp_path / "run.json", {})
    flow = Flow(log, manifest)
    started = asyncio.Event()

    async def forever():
        started.set()
        await asyncio.sleep(3600)

    long = flow.step("forecast", forever, lambda: ())
    flow.step("post", action("post", 0.01, []), lambda f: (), needs=[long])
    await started.wait()
    long.cancel()
    with pytest.raises(asyncio.CancelledError):
        await flow.wait()
    steps = manifest.content["steps"]
    assert steps["forecast"]["state"] == "cancelled"
    assert steps["post"]["state"] == "cancelled"
    assert "forecast cancelled; its action, if it started, runs to its end" in messages


async def test_a_step_needs_steps_of_its_flow(events):
    log, _ = events
    other = Flow(log)
    outside = other.step("outside", action("outside", 0, []), lambda: ())
    with pytest.raises(ValueError, match="not a step of this flow"):
        Flow(log).step("inside", action("inside", 0, []), lambda o: (), needs=[outside])
    await other.wait()


async def test_an_error_making_a_step_s_arguments_is_its_failure(events, tmp_path):
    log, messages = events
    manifest = Manifest(tmp_path / "run.json", {})
    flow = Flow(log, manifest)
    first = flow.step("first", action("first", 0.01, []), lambda: ())
    second = flow.step(
        "second", action("second", 0, []), lambda r: (r["no"],), needs=[first]
    )
    flow.step("third", action("third", 0, []), lambda r: (), needs=[second])
    with pytest.raises(RuntimeError, match="The second step failed: KeyError: 'no'"):
        await flow.wait()
    steps = manifest.content["steps"]
    assert steps["second"]["state"] == "failed"
    assert steps["third"]["state"] == "skipped"


async def test_an_error_after_a_step_is_raised(events, monkeypatch, tmp_path):
    """An error outside a step's action, such as a manifest that cannot be written."""
    log, _ = events
    manifest = Manifest(tmp_path / "run.json", {})
    flow = Flow(log, manifest)
    flow.step("only", action("only", 0, []), lambda: ())

    def broken(name, state, **details):
        if state == "failed":
            raise OSError("disk full")
        if state == "done":
            raise ValueError("no")

    monkeypatch.setattr(manifest, "record", broken)
    with pytest.raises(OSError, match="disk full"):
        await flow.wait()


async def test_a_cancelled_wait_ends_every_step_first(events):
    log, messages = events
    flow = Flow(log)
    started = asyncio.Event()

    async def forever():
        started.set()
        await asyncio.sleep(3600)

    long = flow.step("forecast", forever, lambda: ())
    waiting = asyncio.create_task(flow.wait())
    await started.wait()
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    # The step ended, and logged it, before the wait did
    assert (
        long.cancelled()
        and "forecast cancelled; its action, if it started, runs to its end" in messages
    )


async def test_a_cancelled_step_s_action_runs_to_its_end(events):
    """An action may wait for a Parsl task, which cannot be cancelled."""
    log, _ = events
    flow = Flow(log)
    trace = []
    ended = asyncio.Event()

    async def slow():
        trace.append("start")
        await asyncio.sleep(0.05)
        trace.append("end")
        ended.set()
        raise ValueError("found after the flow was cancelled")

    step = flow.step("forecast", slow, lambda: ())
    while not trace:
        await asyncio.sleep(0.01)
    waiting = asyncio.create_task(flow.wait())
    await asyncio.sleep(0)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    # The flow stopped waiting at once, and the action went on to its end,
    # whose error is retrieved, so asyncio does not log it as never retrieved
    assert step.cancelled() and trace == ["start"]
    await asyncio.wait_for(ended.wait(), 1)
    await asyncio.sleep(0)
    assert trace == ["start", "end"]
