# SPDX-License-Identifier: Apache-2.0
"""Tests of the manifest that records an experiment's steps."""

import asyncio
import json

import pytest

from chiltepin.agents._experiment import Manifest


def read(manifest):
    return json.loads(manifest.path.read_text())


async def test_a_step_is_recorded_with_its_result(tmp_path):
    manifest = Manifest(tmp_path / "run" / "experiment.json", {"cycle": "2024060112"})

    async def action(request, other):
        # The manifest shows the step running while it runs
        assert read(manifest)["steps"]["mesh"]["state"] == "running"
        return {"grid": request["name"], "other": other}

    assert await manifest.step("mesh", action, {"name": "box"}, 3) == {
        "grid": "box",
        "other": 3,
    }
    content = read(manifest)
    assert content["spec"] == {"cycle": "2024060112"}
    assert content["state"] == "running"
    step = content["steps"]["mesh"]
    assert step["state"] == "done"
    assert step["arguments"] == [{"name": "box"}, 3]
    assert step["result"] == {"grid": "box", "other": 3}
    assert step["started"].endswith("Z") and step["finished"].endswith("Z")
    finished = manifest.finish()
    assert finished["state"] == "done" and "finished" in finished
    assert read(manifest) == finished


async def test_a_failed_step_is_recorded_and_raised(tmp_path):
    manifest = Manifest(tmp_path / "experiment.json", {})

    async def action():
        raise FileExistsError("run_dir holds something else")

    with pytest.raises(
        RuntimeError,
        match="The ics step failed: FileExistsError: run_dir holds something else",
    ) as raised:
        await manifest.step("ics", action)
    assert isinstance(raised.value.__cause__, FileExistsError)
    content = read(manifest)
    assert content["state"] == "failed"
    assert content["steps"]["ics"]["state"] == "failed"
    assert content["steps"]["ics"]["error"] == (
        "FileExistsError: run_dir holds something else"
    )


async def test_steps_together_run_at_once_and_all_finish(tmp_path):
    manifest = Manifest(tmp_path / "experiment.json", {})
    running = []

    async def slow(name):
        running.append(name)
        await asyncio.sleep(0.05)
        # Both started before either finished
        assert sorted(running) == ["a", "b"]
        return name

    assert await manifest.together(("a", slow, ("a",)), ("b", slow, ("b",))) == [
        "a",
        "b",
    ]

    async def fail(message):
        await asyncio.sleep(0.01)
        raise ValueError(message)

    async def later(name):
        await asyncio.sleep(0.05)
        return name

    with pytest.raises(RuntimeError, match="The c step failed: ValueError: c"):
        await manifest.together(("c", fail, ("c",)), ("d", later, ("d",)))
    steps = read(manifest)["steps"]
    # The other step ran to its end
    assert steps["c"]["state"] == "failed" and steps["d"]["state"] == "done"


async def test_a_cancelled_step_is_recorded(tmp_path):
    manifest = Manifest(tmp_path / "experiment.json", {})
    started = asyncio.Event()

    async def forever():
        started.set()
        await asyncio.sleep(3600)

    task = asyncio.create_task(manifest.step("forecast", forever))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    content = read(manifest)
    assert content["state"] == "cancelled"
    assert content["steps"]["forecast"]["state"] == "cancelled"


async def test_results_that_are_not_json_are_written_as_text(tmp_path):
    manifest = Manifest(tmp_path / "experiment.json", {"path": tmp_path})

    async def action():
        return {"partitions": {4: tmp_path / "part.4"}}

    await manifest.step("mesh", action)
    content = read(manifest)
    assert content["spec"]["path"] == str(tmp_path)
    assert content["steps"]["mesh"]["result"] == {
        "partitions": {"4": str(tmp_path / "part.4")}
    }
