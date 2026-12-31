# SPDX-License-Identifier: Apache-2.0
"""Tests of the MPAS mesh agent's prompt actions, with their tasks stood in.

The tasks' scripts are run with a stand-in Python, and the prompt task's body
is run with the model and the lookup stood in. tests/test_mpas_mesh_prompt.py
tests reading the model's answer, and the real integration test reads a prompt
with a real model.
"""

import asyncio
import shlex
import subprocess
import sys
from concurrent.futures import Future
from unittest.mock import AsyncMock, Mock

import pytest

from chiltepin.agents.mpas import _mesh_prompt
from chiltepin.agents.mpas import mesh as mesh_module
from chiltepin.agents.mpas._geo_lookup import BOUNDARY_LAYERS, RegionNotFound
from chiltepin.agents.mpas._plot_mesh import REQUIRED_PARTS, layer_path
from chiltepin.agents.mpas.mesh import MeshAgent, _MeshBehavior

MODEL = "bedrock/us.anthropic.claude-sonnet-5-5"
CONFIG = {
    "resolution": "15km",
    "name": "texas",
    "regional": {
        "project_hexes": {
            "center_lat": 31.0,
            "center_lon": -99.0,
            "extent_x_km": 1500,
            "extent_y_km": 1300,
        }
    },
}


@pytest.fixture(autouse=True)
def no_resource_check(monkeypatch):
    """Skip the resource check. Tests of the check set the resources they want."""
    monkeypatch.setattr(
        _MeshBehavior, "_configured_resources", staticmethod(lambda: None)
    )


def define_resources(monkeypatch, *names):
    monkeypatch.setattr(
        _MeshBehavior, "_configured_resources", staticmethod(lambda: set(names))
    )


@pytest.fixture
def behavior(tmp_path):
    return _MeshBehavior(str(tmp_path / "work"))


def done_future(result=None, error=None):
    future = Future()
    if error is None:
        future.set_result(result)
    else:
        future.set_exception(error)
    return future


def fake_python(monkeypatch, tmp_path, body):
    """Make the tasks' Python a shell script running ``body``."""
    path = tmp_path / "fake-python"
    path.write_text("#!/bin/sh\n" + body + "\n")
    path.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(path))
    return path


def write_boundaries(behavior):
    """Write every part each boundary layer needs."""
    for layer in BOUNDARY_LAYERS:
        path = layer_path(behavior._boundaries_dir, layer)
        path.parent.mkdir(parents=True, exist_ok=True)
        for suffix in REQUIRED_PARTS:
            path.with_suffix(suffix).write_bytes(b"shapefile")


def mark_prompting_installed(behavior):
    write_boundaries(behavior)
    (behavior._geo_prefix / ".installed").touch()


def mock_prompting_tasks(monkeypatch, behavior, download=None, check=None):
    """Replace the boundaries download and the check with mocks."""
    download_task = Mock(return_value=done_future(error=download))

    def run_check(**kwargs):
        if check is None:
            mark_prompting_installed(behavior)
        return done_future(error=check)

    check_task = Mock(side_effect=run_check)
    monkeypatch.setattr(behavior, "_download_boundaries", download_task)
    monkeypatch.setattr(behavior, "_check_prompting", check_task)
    return download_task, check_task


# The agent's argument


def test_nominatim_contact(tmp_path):
    assert _MeshBehavior(str(tmp_path)).nominatim_contact is None
    behavior = _MeshBehavior(str(tmp_path), nominatim_contact="me@example.org")
    assert behavior.nominatim_contact == "me@example.org"
    agent = MeshAgent(str(tmp_path), nominatim_contact="a.b@c.d")
    assert agent._behavior.nominatim_contact == "a.b@c.d"


@pytest.mark.parametrize(
    "contact",
    ["", "me", "me@", "@example.org", "me@example", "me @example.org", "a\n@b.c", 5],
)
def test_nominatim_contact_must_be_an_email_address(tmp_path, contact):
    with pytest.raises(ValueError, match="nominatim_contact must be an email"):
        _MeshBehavior(str(tmp_path), nominatim_contact=contact)


def test_long_nominatim_contact(tmp_path):
    with pytest.raises(ValueError, match="nominatim_contact"):
        _MeshBehavior(str(tmp_path), nominatim_contact="a" * 250 + "@b.cd")


# The install's scripts


def test_boundaries_download_script(monkeypatch, tmp_path, behavior):
    record = tmp_path / "record"
    fake_python(
        monkeypatch, tmp_path, f'printf "%s\\n" "$@" > {shlex.quote(str(record))}'
    )
    (behavior._geo_prefix / "natural_earth").mkdir(parents=True)
    (behavior._geo_prefix / ".installed").touch()
    script = _MeshBehavior._download_boundaries.func(behavior)
    done = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    arguments = record.read_text().splitlines()
    assert arguments[0] == "-c"
    assert "download_boundaries" in arguments[1]
    assert arguments[2] == str(behavior._boundaries_dir)
    # The install no longer counts, but nothing downloaded before is removed
    assert not (behavior._geo_prefix / ".installed").exists()
    assert (behavior._geo_prefix / "natural_earth").is_dir()
    assert "rm -rf" not in script


def test_boundaries_download_with_the_real_python(monkeypatch, tmp_path, behavior):
    # The script's own code runs, with the download stood in
    calls = []
    from chiltepin.agents.mpas import _geo_lookup

    monkeypatch.setattr(
        _geo_lookup, "download_map_data", lambda path, layers: calls.append(path)
    )
    script = _MeshBehavior._download_boundaries.func(behavior)
    code = shlex.split(script.splitlines()[-2])[2]
    exec(code.replace("sys.argv[1]", repr(str(behavior._boundaries_dir))), {})
    assert calls == [behavior._boundaries_dir]


@pytest.mark.parametrize("problem", [None, "imports", "boundaries"])
def test_prompting_check_marks_only_a_working_install(
    monkeypatch, tmp_path, behavior, problem
):
    behavior._geo_prefix.mkdir(parents=True)
    if problem == "imports":
        fake_python(monkeypatch, tmp_path, "exit 1")
    elif problem == "boundaries":
        # Imports work, and the boundaries check fails
        fake_python(monkeypatch, tmp_path, '[ "$2" = "" ] && exit 0\nexit 3')
    else:
        fake_python(monkeypatch, tmp_path, "exit 0")
    script = _MeshBehavior._check_prompting.func(behavior)
    done = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert (done.returncode == 0) == (problem is None)
    assert (behavior._geo_prefix / ".installed").is_file() == (problem is None)
    if problem == "imports":
        assert "Install chiltepin[mpas,llm]" in done.stderr


@pytest.mark.parametrize("complete", [True, False])
def test_prompting_check_with_the_real_packages(behavior, complete):
    # The tests have both extras, so the real check runs, and finds the
    # boundaries complete or not
    write_boundaries(behavior)
    if not complete:
        path = layer_path(behavior._boundaries_dir, BOUNDARY_LAYERS[1])
        path.with_suffix(".dbf").unlink()
    script = _MeshBehavior._check_prompting.func(behavior)
    done = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert (done.returncode == 0) == complete, done.stderr
    assert (behavior._geo_prefix / ".installed").is_file() == complete
    if not complete:
        assert "Boundaries are missing" in done.stderr
        assert "admin_1_states_provinces" in done.stderr


# Installing


async def test_install_prompting_runs_both_steps_on_service(monkeypatch, behavior):
    download, check = mock_prompting_tasks(monkeypatch, behavior)
    await behavior.install_prompting()
    assert behavior.prompting_built
    download.assert_called_once_with(
        executor=["service"],
        stdout=str(behavior.log_dir / "prompt_download.stdout"),
        stderr=str(behavior.log_dir / "prompt_download.stderr"),
    )
    check.assert_called_once_with(
        executor=["service"],
        stdout=str(behavior.log_dir / "prompt_check.stdout"),
        stderr=str(behavior.log_dir / "prompt_check.stderr"),
        inputs=[download.return_value],
    )


@pytest.mark.parametrize("problem", ["marker", "layer"])
async def test_install_prompting_replaces_an_unfinished_install(
    monkeypatch, behavior, problem
):
    # An install without a marker, or made before a boundary layer was added,
    # is replaced
    mark_prompting_installed(behavior)
    if problem == "marker":
        (behavior._geo_prefix / ".installed").unlink()
    else:
        path = layer_path(behavior._boundaries_dir, BOUNDARY_LAYERS[0])
        path.with_suffix(".shp").unlink()
    download, check = mock_prompting_tasks(monkeypatch, behavior)
    await behavior.install_prompting()
    download.assert_called_once()
    check.assert_called_once()


async def test_install_prompting_reuses_a_finished_install(monkeypatch, behavior):
    mark_prompting_installed(behavior)
    download, check = mock_prompting_tasks(monkeypatch, behavior)
    await behavior.install_prompting()
    assert behavior.prompting_built
    download.assert_not_called()
    check.assert_not_called()


async def test_prompting_check_that_leaves_no_install_is_an_error(
    monkeypatch, behavior
):
    monkeypatch.setattr(
        behavior, "_download_boundaries", Mock(return_value=done_future())
    )
    monkeypatch.setattr(behavior, "_check_prompting", Mock(return_value=done_future()))
    with pytest.raises(RuntimeError, match="is not usable.*prompt_check.stderr"):
        await behavior.install_prompting()
    assert not behavior.prompting_built


async def test_install_prompting_needs_service(monkeypatch, behavior):
    define_resources(monkeypatch, "compute")
    download, _ = mock_prompting_tasks(monkeypatch, behavior)
    with pytest.raises(RuntimeError, match="'service'"):
        await behavior.install_prompting()
    download.assert_not_called()


async def test_concurrent_prompting_installs_run_once(monkeypatch, behavior):
    pending = Future()
    download, _ = mock_prompting_tasks(monkeypatch, behavior)
    download.return_value = pending
    requests = [asyncio.create_task(behavior.install_prompting()) for _ in range(3)]
    for _ in range(10):
        await asyncio.sleep(0)
    pending.set_result(None)
    await asyncio.gather(*requests)
    assert download.call_count == 1


# Reading a prompt on service


class Answer(str):
    """A model's answer, as the stand-in for the model gives it."""

    refinements = ()
    is_global = True
    resolution = None
    background_resolution = None
    shape = None

    def model_dump(self, mode):
        assert mode == "json"
        return {"name": str(self)}


@pytest.fixture
def stand_ins(monkeypatch):
    """Replace the model and the request builder, recording their arguments.

    Set ``failures`` to errors the request builder raises, in turn, before it
    returns the request.
    """
    calls = {"ask": [], "failures": [], "fallback": None}

    def ask(prompt, model, reasoning_effort=None, correction=None, **kwargs):
        calls["ask"].append((prompt, model, reasoning_effort, correction))
        calls["fix"] = kwargs.get("fix")
        return Answer(f"answer {len(calls['ask'])}")

    def mesh_request(answer, data_dir, buffer_km, **kwargs):
        calls["mesh_request"] = (answer, data_dir, buffer_km, kwargs)
        if calls["failures"]:
            raise calls["failures"].pop(0)
        return dict(CONFIG), calls["fallback"]

    monkeypatch.setattr(_mesh_prompt, "ask", ask)
    monkeypatch.setattr(_mesh_prompt, "mesh_request", mesh_request)
    return calls


def test_read_prompt(tmp_path, stand_ins):
    behavior = _MeshBehavior(str(tmp_path), nominatim_contact="me@example.org")
    result = _MeshBehavior._read_prompt.func(behavior, "Texas", MODEL, 75.0, "low")
    assert result == {"mesh_config": CONFIG, "answer": {"name": "answer 1"}}
    assert stand_ins["ask"] == [("Texas", MODEL, "low", None)]
    assert stand_ins["mesh_request"] == (
        "answer 1",
        behavior._boundaries_dir,
        75.0,
        {
            "nominatim_contact": "me@example.org",
            "cache_dir": behavior._nominatim_cache_dir,
            "prompt": "Texas",
        },
    )


def test_read_prompt_asks_again_when_places_are_not_found(behavior, stand_ins):
    stand_ins["failures"] = [RegionNotFound("No place is named 'Florida'")]
    result = _MeshBehavior._read_prompt.func(behavior, "Florida", MODEL, 50.0, "none")
    assert result == {"mesh_config": CONFIG, "answer": {"name": "answer 2"}}
    # The model is told its answer and why it could not be used
    first, second = stand_ins["ask"]
    assert first[3] is None
    assert second[2] == "none"
    assert second[3] == ("answer 1", "No place is named 'Florida'")
    assert stand_ins["mesh_request"][0] == "answer 2"


def test_read_prompt_returns_the_fallback_it_took(behavior, stand_ins):
    fallback = {"from": "project_hexes rectangle", "to": "create_region polygon"}
    stand_ins["fallback"] = {**fallback, "reason": "It reaches the pole."}
    result = _MeshBehavior._read_prompt.func(behavior, "Arctic", MODEL, 50.0)
    assert result == {
        "mesh_config": CONFIG,
        "answer": {"name": "answer 1"},
        "fallback": stand_ins["fallback"],
    }


def test_read_prompt_asks_again_only_once(behavior, stand_ins):
    stand_ins["failures"] = [RegionNotFound("first"), RegionNotFound("second")]
    result = _MeshBehavior._read_prompt.func(behavior, "Florida", MODEL, 50.0)
    assert result == {"error": "second"}
    assert len(stand_ins["ask"]) == 2


def test_read_prompt_asks_again_when_refinements_break_the_rules(behavior, stand_ins):
    reason = "The band is inside the refinement over Big, a polygon"
    stand_ins["failures"] = [_mesh_prompt.UnfitAnswer(reason)]
    result = _MeshBehavior._read_prompt.func(behavior, "Tropics", MODEL, 50.0, "low")
    assert result == {"mesh_config": CONFIG, "answer": {"name": "answer 2"}}
    # The model is told its answer, why it could not be used, and the rule
    first, second = stand_ins["ask"]
    assert first[3] is None
    assert second[2] == "low"
    assert second[3] == ("answer 1", reason)
    assert stand_ins["fix"] == _mesh_prompt.RULES_FIX
    assert stand_ins["mesh_request"][0] == "answer 2"


@pytest.mark.parametrize(
    "again", [_mesh_prompt.UnfitAnswer("Still in it"), ValueError("Still in it")]
)
def test_read_prompt_asks_again_for_the_rules_only_once(behavior, stand_ins, again):
    stand_ins["failures"] = [_mesh_prompt.UnfitAnswer("In a polygon"), again]
    result = _MeshBehavior._read_prompt.func(behavior, "Tropics", MODEL, 50.0)
    assert result == {"error": "Still in it, when asked again because: In a polygon"}
    assert len(stand_ins["ask"]) == 2


def test_an_answer_asked_for_again_is_not_asked_for_a_third_time(behavior, stand_ins):
    # The agent asked again for refinements that could not be made together
    earlier = {"name": "two", "refinements": [{"region_names": ["Big"]}]}
    stand_ins["failures"] = [_mesh_prompt.UnfitAnswer("In a polygon")]
    result = _MeshBehavior._read_prompt.func(
        behavior, "Big", MODEL, 50.0, correction=(earlier, "They overlap")
    )
    assert result == {"error": "In a polygon"}
    assert len(stand_ins["ask"]) == 1


def test_read_prompt_does_not_ask_again_for_other_problems(behavior, stand_ins):
    # Such as a region too small for its cells, which other places cannot fix
    stand_ins["failures"] = [ValueError("Ask for smaller cells")]
    result = _MeshBehavior._read_prompt.func(behavior, "Colorado", MODEL, 50.0)
    assert result == {"error": "Ask for smaller cells"}
    assert len(stand_ins["ask"]) == 1


def test_read_prompt_errors_hold_no_credentials(monkeypatch, behavior, stand_ins):
    monkeypatch.setenv("SOME_API_KEY", "key-123456789")
    # A prompt that cannot be made into a mesh is returned as its reason
    stand_ins["failures"] = [ValueError("No place is named key-123456789")]
    result = _MeshBehavior._read_prompt.func(behavior, "Texas", MODEL, 50.0)
    assert result == {"error": "No place is named <redacted>"}
    # Anything else is raised, without the original error
    stand_ins["failures"] = [OSError("unreachable with key-123456789")]
    with pytest.raises(RuntimeError) as info:
        _MeshBehavior._read_prompt.func(behavior, "Texas", MODEL, 50.0)
    assert str(info.value) == "OSError: unreachable with <redacted>"
    assert info.value.__cause__ is None
    assert info.value.__suppress_context__


# The actions


def fake_read_prompt(monkeypatch, behavior, result=None, error=None):
    """Replace the prompt task with one returning ``result``, or raising ``error``.

    ``result`` is by default the request of CONFIG.
    """
    result = result or {"mesh_config": dict(CONFIG)}
    task = Mock(return_value=done_future(result, error))
    monkeypatch.setattr(behavior, "_read_prompt", task)
    return task


async def test_mesh_config_from_prompt(monkeypatch, behavior):
    mark_prompting_installed(behavior)
    task = fake_read_prompt(monkeypatch, behavior)
    # The request alone, with no fallback or merges to report
    assert await behavior.mesh_config_from_prompt("Texas", MODEL, 75) == {
        "mesh_config": CONFIG
    }
    task.assert_called_once_with("Texas", MODEL, 75.0, None, executor=["service"])


async def test_mesh_config_from_prompt_passes_the_reasoning_effort(
    monkeypatch, behavior
):
    mark_prompting_installed(behavior)
    task = fake_read_prompt(monkeypatch, behavior)
    await behavior.mesh_config_from_prompt("Texas", MODEL, reasoning_effort="none")
    task.assert_called_once_with("Texas", MODEL, 50.0, "none", executor=["service"])


async def test_mesh_config_from_prompt_installs_prompting_first(monkeypatch, behavior):
    download, _ = mock_prompting_tasks(monkeypatch, behavior)
    fake_read_prompt(monkeypatch, behavior)
    await behavior.mesh_config_from_prompt("Texas", MODEL)
    download.assert_called_once()


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("", MODEL), "prompt must be a non-empty string"),
        (("  ", MODEL), "prompt must be a non-empty string"),
        ((5, MODEL), "prompt must be a non-empty string"),
        (("x" * 10001, MODEL), "at most 10000 characters"),
        (("Texas", ""), "model must be a litellm model string"),
        (("Texas", "a model"), "model must be a litellm model string"),
        (("Texas", "model\x00"), "model must be a litellm model string"),
        (("Texas", None), "model must be a litellm model string"),
        (("Texas", MODEL, "50"), "buffer_km must be a number"),
        (("Texas", MODEL, True), "buffer_km must be a number"),
        (("Texas", MODEL, -1), "buffer_km must be from 0 to 5000"),
        (("Texas", MODEL, 5001), "buffer_km must be from 0 to 5000"),
        (("Texas", MODEL, float("nan")), "buffer_km must be from 0 to 5000"),
        (("Texas", MODEL, 50, ""), "reasoning_effort must be None or a word"),
        (("Texas", MODEL, 50, "None; x"), "reasoning_effort must be None or a word"),
        (("Texas", MODEL, 50, 1), "reasoning_effort must be None or a word"),
    ],
)
async def test_mesh_config_from_prompt_rejects(
    monkeypatch, behavior, arguments, message
):
    task = fake_read_prompt(monkeypatch, behavior)
    with pytest.raises(ValueError, match=message):
        await behavior.mesh_config_from_prompt(*arguments)
    task.assert_not_called()


async def test_prompt_that_cannot_be_made_into_a_mesh(monkeypatch, behavior):
    mark_prompting_installed(behavior)
    fake_read_prompt(monkeypatch, behavior, {"error": "No place is named 'X'"})
    with pytest.raises(
        ValueError, match="cannot be made into a mesh: No place is named 'X'"
    ) as info:
        await behavior.mesh_config_from_prompt("X", MODEL)
    assert info.value.__cause__ is None


async def test_prompt_that_cannot_be_read(monkeypatch, behavior):
    mark_prompting_installed(behavior)
    fake_read_prompt(monkeypatch, behavior, error=RuntimeError("model refused"))
    with pytest.raises(RuntimeError, match="Reading the prompt failed: model refused"):
        await behavior.mesh_config_from_prompt("Texas", MODEL)


async def test_invalid_request_from_a_prompt_is_rejected(monkeypatch, behavior):
    # The request is checked as any other is, whatever the task returned
    mark_prompting_installed(behavior)
    fake_read_prompt(monkeypatch, behavior, {"mesh_config": {"resolution": "0.5km"}})
    with pytest.raises(ValueError, match="parts per edge"):
        await behavior.mesh_config_from_prompt("Texas", MODEL)


async def test_a_global_request_from_a_prompt_may_have_any_resolution(
    monkeypatch, behavior
):
    mark_prompting_installed(behavior)
    request = {"resolution": "7km", "name": "global_7km"}
    fake_read_prompt(monkeypatch, behavior, {"mesh_config": request})
    result = await behavior.mesh_config_from_prompt("a global 7 km mesh", MODEL)
    assert result == {"mesh_config": request}


async def test_request_from_a_prompt_with_a_prompt_is_rejected(monkeypatch, behavior):
    # It would pass as a request with a prompt, which would be read again
    mark_prompting_installed(behavior)
    request = {"prompt": "Texas", "model": MODEL}
    fake_read_prompt(monkeypatch, behavior, {"mesh_config": request})
    with pytest.raises(RuntimeError, match="gave a request with a prompt"):
        await behavior.mesh_config_from_prompt("Texas", MODEL)
    with pytest.raises(RuntimeError, match="gave a request with a prompt"):
        await behavior.generate_mesh(request, "/meshes")


async def test_mesh_config_from_prompt_needs_service(monkeypatch, behavior):
    mark_prompting_installed(behavior)
    define_resources(monkeypatch, "compute")
    task = fake_read_prompt(monkeypatch, behavior)
    with pytest.raises(RuntimeError, match="'service'"):
        await behavior.mesh_config_from_prompt("Texas", MODEL)
    task.assert_not_called()


def fake_full_generate(monkeypatch, behavior):
    """Make only full requests with a mock, leaving prompts to generate_mesh."""
    generate_mesh = behavior.generate_mesh
    made = Mock(return_value=done_future({"static": "/m/texas.static.nc"}))

    async def generate(mesh_config, mesh_data_dir, overwrite=False):
        if "prompt" in mesh_config:
            return await generate_mesh(mesh_config, mesh_data_dir, overwrite)
        return await asyncio.wrap_future(
            made(mesh_config, mesh_data_dir, overwrite=overwrite)
        )

    monkeypatch.setattr(behavior, "generate_mesh", generate)
    return made


@pytest.mark.parametrize(
    ("options", "changes"),
    [
        ({}, {}),
        ({"name": "lone_star"}, {"name": "lone_star"}),
        ({"plot": True}, {"plot": True}),
        ({"plot": False}, {"plot": False}),
        (
            {"ranks": [4, 36]},
            {"ranks": [4, 36]},
        ),
        # A set, which JSON cannot send, comes back as a list
        ({"ranks": {36, 4, 1}}, {"ranks": [1, 4, 36]}),
    ],
)
async def test_generate_mesh_from_a_prompt(monkeypatch, behavior, options, changes):
    mark_prompting_installed(behavior)
    task = fake_read_prompt(monkeypatch, behavior)
    made = fake_full_generate(monkeypatch, behavior)
    request = {
        "prompt": "Texas",
        "model": MODEL,
        "buffer_km": 60,
        "reasoning_effort": "low",
        **options,
    }
    result = await behavior.generate_mesh(request, "/meshes")
    expected = {**CONFIG, **changes}
    # What generate_mesh returns, with the request the prompt became, which
    # makes the same mesh without the prompt
    assert result == {"static": "/m/texas.static.nc", "mesh_config": expected}
    made.assert_called_once_with(expected, "/meshes", overwrite=False)
    task.assert_called_once_with("Texas", MODEL, 60.0, "low", executor=["service"])


async def test_generate_mesh_from_a_prompt_says_which_fallback_it_took(
    monkeypatch, behavior
):
    mark_prompting_installed(behavior)
    fallback = {
        "from": "project_hexes rectangle",
        "to": "create_region polygon",
        "reason": "It reaches the pole.",
    }
    fake_read_prompt(
        monkeypatch, behavior, {"mesh_config": dict(CONFIG), "fallback": fallback}
    )
    fake_full_generate(monkeypatch, behavior)
    result = await behavior.generate_mesh({"prompt": "Arctic", "model": MODEL}, "/m")
    assert result["fallback"] == fallback
    # Reading the prompt alone reports it too
    assert await behavior.mesh_config_from_prompt("Arctic", MODEL) == {
        "mesh_config": CONFIG,
        "fallback": fallback,
    }


async def test_generate_mesh_from_a_prompt_overwrites(monkeypatch, behavior):
    # overwrite is for the request the prompt became
    mark_prompting_installed(behavior)
    fake_read_prompt(monkeypatch, behavior)
    made = fake_full_generate(monkeypatch, behavior)
    request = {"prompt": "Texas", "model": MODEL}
    await behavior.generate_mesh(request, "/meshes", overwrite=True)
    made.assert_called_once_with(CONFIG, "/meshes", overwrite=True)


async def test_generate_mesh_from_a_prompt_by_default(monkeypatch, behavior):
    mark_prompting_installed(behavior)
    task = fake_read_prompt(monkeypatch, behavior)
    fake_full_generate(monkeypatch, behavior)
    await behavior.generate_mesh({"prompt": "Texas", "model": MODEL}, "/meshes")
    task.assert_called_once_with("Texas", MODEL, 50.0, None, executor=["service"])


@pytest.mark.parametrize(
    ("request_", "message"),
    [
        (
            {"prompt": "Texas", "model": MODEL, "resolution": "15km"},
            "with a prompt cannot have resolution, which the prompt gives",
        ),
        (
            {"prompt": "Texas", "model": MODEL, "regional": {}, "resolution": "1km"},
            "cannot have regional or resolution",
        ),
        ({"prompt": "Texas", "model": MODEL, "size": 3}, "Unknown mesh_config keys"),
        ({"prompt": "Texas"}, "with a prompt needs a model"),
        ({"prompt": "", "model": MODEL}, "prompt must be a non-empty string"),
        ({"prompt": "Texas", "model": "a b"}, "model must be a litellm"),
        ({"prompt": "Texas", "model": MODEL, "buffer_km": -1}, "buffer_km must be"),
        (
            {"prompt": "Texas", "model": MODEL, "reasoning_effort": "LOTS"},
            "reasoning_effort must be",
        ),
        ({"prompt": "Texas", "model": MODEL, "name": "a/b"}, "valid file name"),
        ({"prompt": "Texas", "model": MODEL, "ranks": [0]}, "ranks must be a list"),
        ({"prompt": "Texas", "model": MODEL, "plot": "yes"}, "plot must be True"),
    ],
)
async def test_generate_mesh_rejects_prompt_requests(
    monkeypatch, behavior, request_, message
):
    task = fake_read_prompt(monkeypatch, behavior)
    with pytest.raises(ValueError, match=message):
        await behavior.generate_mesh(request_, "/meshes")
    task.assert_not_called()


@pytest.mark.parametrize(
    ("request_", "installed"),
    [
        ({}, ["prompting"]),
        ({"ranks": [4], "plot": True}, ["prompting", "metis", "plotting"]),
    ],
)
async def test_tools_for_a_prompt_request(monkeypatch, behavior, request_, installed):
    # The program for the prompt's region is known only once it is read
    calls = []
    for tool in ("prompting", "metis", "plotting", "mpas_tools", "limited_area"):

        async def install(tool=tool):
            calls.append(tool)

        monkeypatch.setattr(behavior, f"install_{tool}", install)
    task = fake_read_prompt(monkeypatch, behavior)
    request = {"prompt": "Texas", "model": MODEL, **request_}
    await behavior.ensure_tools_installed(request)
    assert calls == installed
    task.assert_not_called()


def test_prompting_paths(behavior):
    assert behavior._geo_prefix == behavior.work_dir / "geo"
    assert behavior._boundaries_dir == behavior.work_dir / "geo" / "natural_earth"
    assert behavior._nominatim_cache_dir == behavior.work_dir / "geo" / "nominatim"
    assert mesh_module._MAX_PROMPT_CHARS == 10_000


# Refinements that cannot be made together

REGION = {
    "resolution": "15km",
    "circle": {"center_lat": 40.0, "center_lon": -100.0, "radius_km": 3000},
}
REFINED = {
    "resolution": "60km",
    "name": "refined",
    "refinements": [
        {
            **REGION,
            "refinements": [
                {
                    "resolution": "3km",
                    "circle": {
                        "center_lat": 40.0,
                        "center_lon": -100.0,
                        "radius_km": 1000,
                    },
                }
            ],
        }
    ],
}
LABELS = {
    "refinements[0]": "the refinement over Big",
    "refinements[0].refinements[0]": "the refinement over Small",
}
MEETING = "The transitions of refinements[0].refinements[0] and refinements[1] overlap"


@pytest.fixture
def left_out(monkeypatch):
    """Replace the check of an answer given again, recording what it is asked."""
    calls = {"left_out": []}

    def places_left_out(earlier, mesh_config, lookup):
        calls["args"] = (earlier, mesh_config, lookup)
        return calls["left_out"]

    monkeypatch.setattr(_mesh_prompt, "places_left_out", places_left_out)
    return calls


def test_read_prompt_tells_the_model_why_refinements_cannot_be_made(
    monkeypatch, behavior, stand_ins, left_out
):
    from chiltepin.agents.mpas import _geo_lookup

    looked_up = []
    monkeypatch.setattr(
        _geo_lookup,
        "lookup_region",
        lambda *args, **kwargs: looked_up.append((args, kwargs)) or "outline",
    )
    earlier = {"name": "two", "refinements": [{"region_names": ["Big"]}]}
    result = _MeshBehavior._read_prompt.func(
        behavior, "Big", MODEL, 50.0, correction=(earlier, "They overlap")
    )
    assert result == {"mesh_config": CONFIG, "answer": {"name": "answer 1"}}
    ((_, _, _, (answer, reason)),) = stand_ins["ask"]
    assert answer == _mesh_prompt.MeshPromptResponse(**earlier)
    assert reason == "They overlap"
    assert stand_ins["fix"] == _mesh_prompt.NESTING_FIX
    # The new answer is checked against the earlier one's places, looked up
    # as they are for a request
    checked, config, lookup = left_out["args"]
    assert checked == answer and config == CONFIG
    assert lookup(["Big"], ["Hole"]) == "outline"
    assert looked_up == [
        (
            (["Big"], behavior._boundaries_dir),
            {
                "exclude_names": ["Hole"],
                "nominatim_contact": None,
                "cache_dir": behavior._nominatim_cache_dir,
            },
        )
    ]


def test_read_prompt_refuses_a_new_answer_leaving_out_places(
    behavior, stand_ins, left_out
):
    left_out["left_out"] = ["Small, Hole", "Far"]
    earlier = {"name": "two", "refinements": [{"region_names": ["Big"]}]}
    result = _MeshBehavior._read_prompt.func(
        behavior, "Big", MODEL, 50.0, correction=(earlier, "They overlap")
    )
    assert result == {
        "error": "The model's new answer no longer refines Small, Hole; Far"
    }


def test_read_prompt_refuses_a_new_answer_of_another_kind(
    behavior, stand_ins, left_out
):
    earlier = {"name": "two", "region_names": ["Big"]}
    result = _MeshBehavior._read_prompt.func(
        behavior, "Big", MODEL, 50.0, correction=(earlier, "They overlap")
    )
    assert result == {
        "error": "The model's new answer makes a global mesh, not a limited area "
        "as before"
    }
    assert "args" not in left_out


def test_read_prompt_does_not_ask_the_model_about_earlier_places(
    monkeypatch, behavior, stand_ins
):
    def places_left_out(earlier, mesh_config, lookup):
        raise RegionNotFound("No place is named 'Atlantis'")

    monkeypatch.setattr(_mesh_prompt, "places_left_out", places_left_out)
    earlier = {"name": "two", "refinements": [{"region_names": ["Atlantis"]}]}
    result = _MeshBehavior._read_prompt.func(
        behavior, "Big", MODEL, 50.0, correction=(earlier, "They overlap")
    )
    assert result == {
        "error": "The earlier answer's places could not be looked up again: No "
        "place is named 'Atlantis'"
    }
    assert len(stand_ins["ask"]) == 1


def test_read_prompt_checks_places_only_when_asked_again(behavior, stand_ins, left_out):
    _MeshBehavior._read_prompt.func(behavior, "Big", MODEL, 50.0)
    assert "args" not in left_out


def test_read_prompt_names_the_refinements_of_its_answer(
    monkeypatch, behavior, stand_ins
):
    class Refined(Answer):
        refinements = (_mesh_prompt.RefinementAnswer(region_names=["One"]),)

    monkeypatch.setattr(_mesh_prompt, "ask", lambda *args, **kwargs: Refined("a"))
    monkeypatch.setattr(_mesh_prompt, "refinement_labels", lambda answer: LABELS)
    result = _MeshBehavior._read_prompt.func(behavior, "Big", MODEL, 50.0)
    assert result["labels"] == LABELS


def reads(monkeypatch, behavior, *results):
    """Replace the prompt task with one returning each result in turn."""
    task = Mock(side_effect=[done_future(result) for result in results])
    monkeypatch.setattr(behavior, "_read_prompt", task)
    return task


def overlap_checks(monkeypatch, behavior, *errors):
    """Replace the overlap check with one raising each error in turn, or None."""
    checked = []

    async def check(mesh_config):
        checked.append(mesh_config)
        error = errors[len(checked) - 1]
        if isinstance(error, list):
            # Siblings that meet
            raise mesh_module.SiblingsMeet(error[0]["reason"], error)
        if error is not None:
            raise ValueError(error)

    monkeypatch.setattr(behavior, "_check_overlaps", check)
    return checked


ANSWER = {
    "refinements": [
        {"region_names": ["Big"]},
        {"region_names": ["Small", "Hole"], "inside": 0},
    ]
}


def refined_result(name, answer=ANSWER):
    return {
        "mesh_config": {**REFINED, "name": name},
        "answer": {"name": name, **answer},
        "labels": LABELS,
    }


async def test_refinements_from_a_prompt_are_checked_on_compute(monkeypatch, behavior):
    mark_prompting_installed(behavior)
    task = reads(monkeypatch, behavior, refined_result("first"))
    checked = overlap_checks(monkeypatch, behavior, None)
    config = (await behavior.mesh_config_from_prompt("Big", MODEL))["mesh_config"]
    assert config == {**REFINED, "name": "first"}
    assert checked == [config]
    task.assert_called_once()


async def test_the_model_is_asked_again_when_refinements_meet(monkeypatch, behavior):
    mark_prompting_installed(behavior)
    task = reads(
        monkeypatch, behavior, refined_result("first"), refined_result("second")
    )
    checked = overlap_checks(monkeypatch, behavior, MEETING, None)
    result = await behavior.mesh_config_from_prompt("Big", MODEL, 75)
    assert result["mesh_config"]["name"] == "second" and len(checked) == 2
    assert "merged" not in result
    first, second = task.call_args_list
    assert first.kwargs == {"executor": ["service"]}
    assert second.args == ("Big", MODEL, 75.0, None)
    assert second.kwargs == {
        "executor": ["service"],
        "correction": (
            {"name": "first", **ANSWER},
            "The transitions of the refinement over Small and refinements[1] overlap",
        ),
    }


async def test_refinements_that_meet_again_are_refused(monkeypatch, behavior):
    mark_prompting_installed(behavior)
    reads(monkeypatch, behavior, refined_result("first"), refined_result("second"))
    overlap_checks(monkeypatch, behavior, MEETING, "refinements[0] meets it")
    with pytest.raises(ValueError) as info:
        await behavior.mesh_config_from_prompt("Big", MODEL)
    assert str(info.value) == (
        "The prompt cannot be made into a mesh: The refinement over Big meets it"
    )


async def test_an_answer_again_that_cannot_be_made_says_why_it_was_asked(
    monkeypatch, behavior
):
    mark_prompting_installed(behavior)
    reads(monkeypatch, behavior, refined_result("first"), {"error": "No place X"})
    overlap_checks(monkeypatch, behavior, MEETING)
    with pytest.raises(ValueError) as info:
        await behavior.mesh_config_from_prompt("Big", MODEL)
    assert str(info.value) == (
        "The prompt cannot be made into a mesh: No place X, when asked again "
        "because: The transitions of the refinement over Small and refinements[1] "
        "overlap"
    )


async def test_an_answer_again_with_one_region_is_not_checked(monkeypatch, behavior):
    mark_prompting_installed(behavior)
    single = {
        "mesh_config": {**REFINED, "refinements": [REGION]},
        "answer": {"refinements": [{"region_names": ["Big", "Small", "Hole"]}]},
    }
    reads(monkeypatch, behavior, refined_result("first"), single)
    checked = overlap_checks(monkeypatch, behavior, MEETING)
    result = await behavior.mesh_config_from_prompt("Big", MODEL)
    assert result == {"mesh_config": single["mesh_config"]}
    assert len(checked) == 1


async def test_one_region_from_a_prompt_needs_no_check(monkeypatch, behavior):
    mark_prompting_installed(behavior)
    single = {"mesh_config": {**REFINED, "refinements": [REGION]}}
    reads(monkeypatch, behavior, single)
    checked = overlap_checks(monkeypatch, behavior)
    assert await behavior.mesh_config_from_prompt("Big", MODEL) == single
    assert checked == []


async def test_a_model_failing_when_asked_again_says_why_it_was(monkeypatch, behavior):
    mark_prompting_installed(behavior)
    task = Mock(
        side_effect=[
            done_future(refined_result("first")),
            done_future(error=RuntimeError("model refused")),
        ]
    )
    monkeypatch.setattr(behavior, "_read_prompt", task)
    overlap_checks(monkeypatch, behavior, MEETING)
    with pytest.raises(RuntimeError) as info:
        await behavior.mesh_config_from_prompt("Big", MODEL)
    assert str(info.value) == (
        "Reading the prompt failed: model refused, when asked again because: The "
        "transitions of the refinement over Small and refinements[1] overlap"
    )


@pytest.mark.parametrize(
    ("defined", "missing"), [(["service"], "'compute'"), ([], "'service'")]
)
async def test_reading_a_prompt_needs_compute_first(
    monkeypatch, behavior, defined, missing
):
    define_resources(monkeypatch, *defined)
    install = AsyncMock()
    monkeypatch.setattr(behavior, "install_prompting", install)
    task = reads(monkeypatch, behavior, refined_result("first"))
    with pytest.raises(RuntimeError, match=missing):
        await behavior.mesh_config_from_prompt("Big", MODEL)
    install.assert_not_awaited()
    task.assert_not_called()


async def test_invalid_refinements_from_a_prompt_are_named_by_place(
    monkeypatch, behavior
):
    mark_prompting_installed(behavior)
    result = refined_result("first")
    result["mesh_config"] = {
        **REFINED,
        "refinements": [{**REGION, "resolution": "90km"}],
    }
    reads(monkeypatch, behavior, result)
    with pytest.raises(
        ValueError, match=r"^The refinement over Big is 90.35 km, which is not finer"
    ):
        await behavior.mesh_config_from_prompt("Big", MODEL)


# Siblings that meet, merged


SIBLINGS = [{"paths": ["0", "1"], "reason": "refinements[0] meets refinements[1]"}]
MERGED = [{"places": ["Big", "Small"], "resolution": "15km", "reason": "They meet"}]


def merges(monkeypatch, behavior, *results, error=None):
    """Replace the merge task with one returning each result in turn."""
    futures = [done_future(result) for result in results]
    if error is not None:
        futures = [done_future(error=error)]
    task = Mock(side_effect=futures)
    monkeypatch.setattr(behavior, "_merge_siblings", task)
    return task


async def test_siblings_of_one_resolution_that_meet_are_merged(monkeypatch, behavior):
    mark_prompting_installed(behavior)
    reads(monkeypatch, behavior, refined_result("first"))
    merged = {**refined_result("merged"), "merged": MERGED}
    task = merges(monkeypatch, behavior, merged)
    checked = overlap_checks(monkeypatch, behavior, SIBLINGS, None)
    result = await behavior.mesh_config_from_prompt("Big", MODEL, 75)
    assert result["mesh_config"]["name"] == "merged" and len(checked) == 2
    # Reading the prompt alone reports the merges too
    assert result["merged"] == MERGED
    assert task.call_args.args == (
        "Big",
        75.0,
        refined_result("first")["answer"],
        refined_result("first")["mesh_config"],
        SIBLINGS,
    )
    assert task.call_args.kwargs == {"executor": ["service"]}


async def test_a_prompt_s_merges_are_in_its_result(monkeypatch, behavior):
    mark_prompting_installed(behavior)
    reads(monkeypatch, behavior, refined_result("first"))
    merges(monkeypatch, behavior, {**refined_result("merged"), "merged": MERGED})
    overlap_checks(monkeypatch, behavior, SIBLINGS, None)
    fake_full_generate(monkeypatch, behavior)
    result = await behavior.generate_mesh({"prompt": "Big", "model": MODEL}, "/m")
    assert result["merged"] == MERGED


async def test_siblings_that_cannot_be_merged_are_asked_about(monkeypatch, behavior):
    mark_prompting_installed(behavior)
    task = reads(
        monkeypatch, behavior, refined_result("first"), refined_result("second")
    )
    merges(monkeypatch, behavior, {"merged": []})
    overlap_checks(monkeypatch, behavior, SIBLINGS, None)
    result = await behavior.mesh_config_from_prompt("Big", MODEL)
    assert result["mesh_config"]["name"] == "second" and "merged" not in result
    assert task.call_args.kwargs["correction"][1] == (
        "The refinement over Big meets refinements[1]"
    )


async def test_a_merge_that_cannot_be_made_is_asked_about(monkeypatch, behavior):
    mark_prompting_installed(behavior)
    task = reads(
        monkeypatch, behavior, refined_result("first"), refined_result("second")
    )
    merges(monkeypatch, behavior, {"error": "It is too wide"})
    overlap_checks(monkeypatch, behavior, SIBLINGS, None)
    result = await behavior.mesh_config_from_prompt("Big", MODEL)
    assert result["mesh_config"]["name"] == "second"
    assert task.call_args.kwargs["correction"][1] == (
        "Merging refinements whose transitions meet: It is too wide"
    )


async def test_a_merge_that_fails_to_run(monkeypatch, behavior):
    mark_prompting_installed(behavior)
    reads(monkeypatch, behavior, refined_result("first"))
    merges(monkeypatch, behavior, error=OSError("lost"))
    overlap_checks(monkeypatch, behavior, SIBLINGS)
    with pytest.raises(RuntimeError, match="Merging refinements failed: lost"):
        await behavior.mesh_config_from_prompt("Big", MODEL)


async def test_an_invalid_merged_request_is_named_by_place(monkeypatch, behavior):
    invalid = refined_result("merged")
    invalid["mesh_config"] = {
        **REFINED,
        "refinements": [{**REGION, "resolution": "90km"}],
    }
    merges(monkeypatch, behavior, {**invalid, "merged": MERGED})
    overlap_checks(monkeypatch, behavior, SIBLINGS)
    with pytest.raises(mesh_module.Unsettled) as info:
        await behavior._settled("Big", 50.0, refined_result("first"), [])
    assert str(info.value).startswith(
        "Merging refinements whose transitions meet made a request that cannot be "
        "made: The refinement over Big is 90.35 km"
    )


async def test_merges_of_an_answer_given_again_replace_the_first_s(
    monkeypatch, behavior
):
    mark_prompting_installed(behavior)
    reads(monkeypatch, behavior, refined_result("first"), refined_result("second"))
    merges(
        monkeypatch,
        behavior,
        {**refined_result("merged"), "merged": MERGED},
        {**refined_result("again"), "merged": MERGED[:1]},
    )
    # Merged, then a child does not fit, then asked again, merged and made
    overlap_checks(monkeypatch, behavior, SIBLINGS, "It does not fit", SIBLINGS, None)
    config, _, merged = await behavior._request_from_prompt("Big", MODEL, 50, None)
    assert config["name"] == "again" and merged == MERGED[:1]


# The merge task


@pytest.fixture
def merge_stand_ins(monkeypatch):
    calls = {"merges": MERGED, "error": None}

    def merge_siblings(answer, mesh_config, meeting):
        calls["merge"] = (answer, mesh_config, meeting)
        if calls["error"] is not None:
            raise calls["error"]
        return answer, calls["merges"]

    def mesh_request(answer, data_dir, buffer_km, **kwargs):
        calls["mesh_request"] = (answer, data_dir, buffer_km, kwargs)
        return dict(CONFIG), calls.get("fallback")

    monkeypatch.setattr(_mesh_prompt, "merge_siblings", merge_siblings)
    monkeypatch.setattr(_mesh_prompt, "mesh_request", mesh_request)
    monkeypatch.setattr(_mesh_prompt, "refinement_labels", lambda answer: LABELS)
    return calls


def test_merge_task(behavior, merge_stand_ins):
    answer = {"name": "two", "refinements": [{"region_names": ["Big"]}]}
    merge_stand_ins["fallback"] = {"from": "a", "to": "b", "reason": "c"}
    result = _MeshBehavior._merge_siblings.func(
        behavior, "Big", 60.0, answer, REFINED, SIBLINGS
    )
    earlier = _mesh_prompt.MeshPromptResponse(**answer)
    assert merge_stand_ins["merge"] == (earlier, REFINED, SIBLINGS)
    assert merge_stand_ins["mesh_request"][1:3] == (behavior._boundaries_dir, 60.0)
    assert merge_stand_ins["mesh_request"][3]["prompt"] == "Big"
    assert result == {
        "mesh_config": CONFIG,
        "answer": earlier.model_dump(mode="json"),
        "labels": LABELS,
        "merged": MERGED,
        "fallback": {"from": "a", "to": "b", "reason": "c"},
    }


def test_merge_task_without_siblings_to_merge(behavior, merge_stand_ins):
    merge_stand_ins["merges"] = []
    answer = {"name": "two"}
    result = _MeshBehavior._merge_siblings.func(
        behavior, "Big", 60.0, answer, REFINED, SIBLINGS
    )
    assert result == {"merged": []} and "mesh_request" not in merge_stand_ins


def test_merge_task_errors(monkeypatch, behavior, merge_stand_ins):
    monkeypatch.setenv("SOME_API_KEY", "key-123456789")
    merge_stand_ins["error"] = ValueError("Too wide for key-123456789")
    args = (behavior, "Big", 60.0, {"name": "two"}, REFINED, SIBLINGS)
    assert _MeshBehavior._merge_siblings.func(*args) == {
        "error": "Too wide for <redacted>"
    }
    merge_stand_ins["error"] = OSError("key-123456789 lost")
    with pytest.raises(RuntimeError, match="OSError: <redacted> lost"):
        _MeshBehavior._merge_siblings.func(*args)


async def test_the_model_is_told_of_the_merged_answer_its_reason_is_about(
    monkeypatch, behavior
):
    mark_prompting_installed(behavior)
    first = refined_result("first")
    merged = {
        **refined_result("merged"),
        "answer": {"name": "merged", "refinements": [{"region_names": ["Both"]}]},
        "labels": {"refinements[0]": "the refinement over Both"},
        "merged": MERGED,
    }
    task = reads(monkeypatch, behavior, first, refined_result("again"))
    merges(monkeypatch, behavior, merged)
    # Merged, and then the merged region does not fit
    overlap_checks(monkeypatch, behavior, SIBLINGS, "refinements[0] does not fit", None)
    config, _, merged_now = await behavior._request_from_prompt("Big", MODEL, 50, None)
    assert config["name"] == "again" and merged_now == []
    assert task.call_args.kwargs["correction"] == (
        merged["answer"],
        "The refinement over Both does not fit",
    )


async def test_a_refusal_after_asking_again_is_said_once(monkeypatch, behavior):
    mark_prompting_installed(behavior)
    reads(monkeypatch, behavior, refined_result("first"), refined_result("again"))
    merges(monkeypatch, behavior, {"error": "Too wide"}, {"error": "Still too wide"})
    overlap_checks(monkeypatch, behavior, SIBLINGS, SIBLINGS)
    with pytest.raises(ValueError) as info:
        await behavior.mesh_config_from_prompt("Big", MODEL)
    assert str(info.value) == (
        "The prompt cannot be made into a mesh: Merging refinements whose "
        "transitions meet: Still too wide"
    )
