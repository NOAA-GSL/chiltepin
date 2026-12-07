# SPDX-License-Identifier: Apache-2.0
"""Tests of the layout of an experiment directory."""

import datetime as dt
import os
from pathlib import Path

import pytest

from chiltepin.experiment import Experiment


def test_an_experiment_s_paths(tmp_path):
    experiment = Experiment(tmp_path / "exp")
    assert experiment.root == tmp_path / "exp"
    assert experiment.tools == tmp_path / "exp" / "tools"
    assert experiment.meshes == tmp_path / "exp" / "meshes"
    assert experiment.cycle("2024060112") == tmp_path / "exp" / "2024060112"
    assert (
        experiment.cycle(dt.datetime(2024, 6, 1, 12)) == tmp_path / "exp" / "2024060112"
    )
    assert experiment.step("2024060112", "ungrib") == (
        tmp_path / "exp" / "2024060112" / "ungrib"
    )
    assert experiment.input_data("2024060112") == (
        tmp_path / "exp" / "2024060112" / "input_data.json"
    )
    assert repr(experiment) == f"Experiment({str(tmp_path / 'exp')!r})"
    # Nothing is made
    assert not (tmp_path / "exp").exists()


def test_a_relative_root_is_made_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert Experiment("exp").root == tmp_path / "exp"
    assert Experiment("~/exp").root == Path(os.path.expanduser("~")) / "exp"


@pytest.mark.parametrize(
    ("cycle", "message"),
    [
        ("20240601", "A cycle is a time or YYYYMMDDHH"),
        (2024060112, "A cycle is a time or YYYYMMDDHH"),
        ("2024063112", "not a real time"),
    ],
)
def test_a_cycle_that_is_not_one_is_refused(cycle, message):
    with pytest.raises(ValueError, match=message):
        Experiment("/exp").cycle(cycle)


@pytest.mark.parametrize("name", ["", ".", "..", "a/b", "a\x00b", 3])
def test_a_step_is_a_plain_directory_name(name):
    with pytest.raises(ValueError, match="A step's name is a plain directory name"):
        Experiment("/exp").step("2024060112", name)
