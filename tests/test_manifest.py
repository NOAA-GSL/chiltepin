# SPDX-License-Identifier: Apache-2.0
"""Tests of the JSON record of a run's steps."""

import json

from chiltepin.agents._manifest import Manifest


def read(manifest):
    return json.loads(manifest.path.read_text())


def test_the_manifest_records_each_step_s_states(tmp_path):
    manifest = Manifest(tmp_path / "run" / "experiment.json", {"cycle": "2024060112"})
    # Until its run starts, it is pending, and writes nothing
    assert manifest.content["state"] == "pending"
    assert "started" not in manifest.content
    assert not manifest.path.exists()
    # The first step's record starts the run
    manifest.record("mesh", "waiting", needs=[])
    content = read(manifest)
    assert content["spec"] == {"cycle": "2024060112"}
    assert content["state"] == "running" and content["started"].endswith("Z")
    assert content["steps"]["mesh"] == {"state": "waiting", "needs": []}
    manifest.record("mesh", "running", arguments=[{"name": "box"}])
    assert read(manifest)["steps"]["mesh"]["started"].endswith("Z")
    manifest.record("mesh", "done", result={"grid": tmp_path / "box.grid.nc"})
    step = read(manifest)["steps"]["mesh"]
    assert step["state"] == "done" and step["needs"] == []
    assert step["arguments"] == [{"name": "box"}]
    # What is not JSON is written as text
    assert step["result"] == {"grid": str(tmp_path / "box.grid.nc")}
    assert step["finished"].endswith("Z")
    finished = manifest.finish("done")
    assert finished["state"] == "done" and "finished" in finished
    assert read(manifest) == json.loads(json.dumps(finished, default=str))


def test_a_run_starts_once(tmp_path):
    manifest = Manifest(tmp_path / "experiment.json", {})
    manifest.start()
    started = read(manifest)["started"]
    assert read(manifest)["state"] == "running"
    manifest.content["started"] = "earlier"
    # Starting again, or recording a step, keeps the first start
    manifest.start()
    manifest.record("mesh", "waiting", needs=[])
    assert manifest.content["started"] == "earlier" and started.endswith("Z")


def test_a_run_that_never_started_can_finish(tmp_path):
    manifest = Manifest(tmp_path / "experiment.json", {})
    content = manifest.finish("failed")
    assert content["state"] == "failed" and "started" not in content
    assert read(manifest) == content
