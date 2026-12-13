# SPDX-License-Identifier: Apache-2.0
"""Tests of the JSON record of a run's steps."""

import json

from chiltepin.agents._manifest import Manifest


def read(manifest):
    return json.loads(manifest.path.read_text())


def test_the_manifest_records_each_step_s_states(tmp_path):
    manifest = Manifest(tmp_path / "run" / "experiment.json", {"cycle": "2024060112"})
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
