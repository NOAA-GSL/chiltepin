# SPDX-License-Identifier: Apache-2.0
"""Tests of the plot agent's actions, with its tasks stood in, and its scripts."""

import asyncio
import json
import pickle
import shlex
import subprocess
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import Mock

import pytest
from parsl.app.errors import BashExitFailure

from chiltepin.agents.mpas import _plot_mesh
from chiltepin.agents.plots import PlotAgent
from chiltepin.agents.plots import plots as module
from chiltepin.agents.plots.plots import _PlotBehavior

TIMES = ("2024-06-01T12:00:00Z", "2024-06-01T18:00:00Z")


def done_future(result=None, error=None):
    future = Future()
    if error is None:
        future.set_result(result)
    else:
        future.set_exception(error)
    return future


@pytest.fixture
def behavior(monkeypatch):
    monkeypatch.setattr(
        _PlotBehavior,
        "_configured_resources",
        staticmethod(lambda: {"service", "compute"}),
    )
    return _PlotBehavior()


def write_layers(map_data):
    """Write each layer's required parts, as the download leaves them."""
    for layer in module.LAYERS:
        path = _plot_mesh.layer_path(map_data, layer)
        path.parent.mkdir(parents=True, exist_ok=True)
        for suffix in _plot_mesh.REQUIRED_PARTS:
            path.with_suffix(suffix).write_bytes(b"layer")


def stand_in_install(monkeypatch, behavior, fail=None, mark=True):
    """Replace the install's tasks, which mark the install unless told not to."""
    calls = []
    fail = fail or {}

    def download(directory, **kwargs):
        calls.append(("download", directory, kwargs))
        return done_future(error=fail.get("download"))

    def check(directory, **kwargs):
        calls.append(("check", directory, kwargs))
        if "check" not in fail and mark:
            (Path(directory) / ".installed").touch()
        return done_future(error=fail.get("check"))

    monkeypatch.setattr(behavior, "_download_layers", Mock(side_effect=download))
    monkeypatch.setattr(behavior, "_check_plotting", Mock(side_effect=check))
    return calls


def upp_run(directory, times=TIMES, suite="thompson", files=("POSTTWO", "POSTPRS")):
    """Write a run of UPP: its record and its files."""
    directory.mkdir(parents=True)
    outputs = []
    for time in times:
        hour = int(time[11:13]) - 12
        paths = {}
        for name in (*files, "POSTNAT"):
            path = directory / f"{name}.GrbF{hour:02d}"
            path.write_bytes(b"GRIB")
            paths[name] = str(path)
        outputs.append({"time": time, "files": paths})
    record = {"step": "upp", "suite": suite, "outputs": outputs}
    (directory / "upp.json").write_text(json.dumps(record))
    return directory


def stand_in_drawing(monkeypatch, behavior, fail=None, skipped=None, none=()):
    """Replace the drawing task, which draws an image of each time but none's."""
    calls = []
    fail = fail or {}

    def draw(plot_dir, files, output, record, **kwargs):
        # The time's index, as the record's name has it
        index = int(Path(record).stem.split("-")[1])
        calls.append((plot_dir, files, output, record, kwargs))
        if index in fail:
            Path(kwargs["stderr"]).write_text(f"Traceback of {index}\n")
            return done_future(error=fail[index])
        hour = 6 * index
        image = Path(output) / f"temp_2m_f{hour:03d}.png"
        images = {}
        if index not in none:
            image.write_bytes(b"png")
            images = {"temp_2m": str(image)}
        Path(record).write_text(
            json.dumps(
                {
                    "forecast_hour": hour,
                    "images": images,
                    "skipped": skipped or {},
                }
            )
        )
        return done_future()

    monkeypatch.setattr(behavior, "_draw_time", Mock(side_effect=draw))
    return calls


# Settings, scripts and installs


def test_the_agent_is_exported():
    import chiltepin.agents.plots as plots

    assert plots.__all__ == ["PlotAgent"]
    assert plots.PlotAgent is PlotAgent
    assert not hasattr(plots, "_PlotBehavior")


def test_the_agent_imports_no_plotting_packages():
    """The agent runs where the plotting packages may not be."""
    code = (
        "import sys\n"
        "import chiltepin.agents.plots\n"
        "heavy = ('eccodes', 'matplotlib', 'cartopy')\n"
        "print(sorted(m for m in heavy if m in sys.modules))\n"
    )
    done = subprocess.run(
        [module.sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == "[]"


def test_the_drawing_checksum_follows_its_files(monkeypatch, tmp_path):
    first = module.drawing_md5()
    assert first == module.drawing_md5()
    for name in module._DRAWING:
        (tmp_path / name).write_text(name)
    monkeypatch.setattr(module, "__file__", str(tmp_path / "plots.py"))
    other = module.drawing_md5()
    (tmp_path / "maps.yaml").write_text("changed")
    assert len({first, other, module.drawing_md5()}) == 3


async def test_the_behavior_is_picklable_while_requests_wait():
    """Task submission pickles the behavior while an install holds its lock."""
    behavior = _PlotBehavior()
    lock = behavior._locks.setdefault("install:/x", asyncio.Lock())
    await lock.acquire()
    waiter = asyncio.create_task(lock.acquire())
    await asyncio.sleep(0.05)
    restored = pickle.loads(pickle.dumps(behavior))
    assert restored._locks == {}
    lock.release()
    await waiter
    lock.release()


def test_the_download_script_downloads_the_layers_to_where_cartopy_reads(
    monkeypatch, tmp_path
):
    script = _PlotBehavior._download_layers.func(_PlotBehavior(), str(tmp_path))
    assert "set -eu -o pipefail" in script
    line = next(line for line in script.splitlines() if "download_map_data" in line)
    assert script.index('rm -f "$prefix/.installed"') < script.index(line)
    python, option, code, target = shlex.split(line)
    assert (python, option, target) == (
        module.sys.executable,
        "-c",
        str(tmp_path / "natural_earth"),
    )
    # Its code, with the layers' download stood in
    calls = []
    monkeypatch.setattr(
        _plot_mesh,
        "download_map_data",
        lambda path, layers: calls.append((path, layers)),
    )
    monkeypatch.setattr(module.sys, "argv", ["-c", target])
    exec(code, {})
    assert calls == [(Path(target), [tuple(layer) for layer in module.LAYERS])]


def test_the_check_script_marks_a_usable_install(tmp_path):
    write_layers(tmp_path / "natural_earth")
    script = _PlotBehavior._check_plotting.func(_PlotBehavior(), str(tmp_path))
    done = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert (tmp_path / ".installed").is_file()


def test_the_check_script_fails_without_a_layer(tmp_path):
    write_layers(tmp_path / "natural_earth")
    path = _plot_mesh.layer_path(tmp_path / "natural_earth", _plot_mesh.STATES)
    path.with_suffix(".dbf").unlink()
    script = _PlotBehavior._check_plotting.func(_PlotBehavior(), str(tmp_path))
    done = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert done.returncode == 1
    assert "ne_10m_admin_1_states_provinces_lines.dbf is missing" in done.stderr
    assert not (tmp_path / ".installed").exists()


def test_the_check_script_fails_without_the_plotting_packages(tmp_path):
    write_layers(tmp_path / "natural_earth")
    script = _PlotBehavior._check_plotting.func(_PlotBehavior(), str(tmp_path))
    script = script.replace(
        "import cartopy, eccodes, matplotlib, numpy", "import no_such_package"
    )
    done = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert done.returncode == 1
    assert "Install chiltepin[plots]" in done.stderr


async def test_plotting_is_installed_on_service_and_compute(
    monkeypatch, behavior, tmp_path
):
    calls = stand_in_install(monkeypatch, behavior)
    await behavior.install_plotting(str(tmp_path / "plots"))
    download, check = calls
    assert (download[1], download[2]["executor"]) == (
        str(tmp_path / "plots"),
        ["service"],
    )
    assert download[2]["stdout"] == str(tmp_path / "plots/logs/plot_download.stdout")
    assert check[2]["executor"] == ["compute"]
    assert check[2]["stderr"] == str(tmp_path / "plots/logs/plot_check.stderr")
    assert len(check[2]["inputs"]) == 1
    # Installed, it is not installed again
    await behavior.install_plotting(str(tmp_path / "plots"))
    assert len(calls) == 2


@pytest.mark.parametrize(
    ("fail", "message"),
    [
        (
            {"download": BashExitFailure("download", 1)},
            r"Plotting download failed \(exit 1\), see .*plot_download.stderr",
        ),
        (
            {"check": BashExitFailure("check", 1)},
            r"Plotting check failed \(exit 1\), see .*plot_check.stderr",
        ),
        ({"check": OSError("worker lost")}, "Plotting check failed: worker lost"),
    ],
)
async def test_a_failed_install_says_why(
    monkeypatch, behavior, tmp_path, fail, message
):
    stand_in_install(monkeypatch, behavior, fail=fail)
    with pytest.raises(RuntimeError, match=message):
        await behavior.install_plotting(str(tmp_path / "plots"))


async def test_a_check_that_marks_nothing_fails(monkeypatch, behavior, tmp_path):
    stand_in_install(monkeypatch, behavior, mark=False)
    with pytest.raises(RuntimeError, match="finished but .* is not marked installed"):
        await behavior.install_plotting(str(tmp_path / "plots"))


async def test_installing_needs_service_and_compute(monkeypatch, tmp_path):
    monkeypatch.setattr(
        _PlotBehavior,
        "_configured_resources",
        staticmethod(lambda: {"compute", "_parsl_internal"}),
    )
    with pytest.raises(
        RuntimeError,
        match=r"Installing plotting needs the resource 'service'.*\['compute'\]",
    ):
        await _PlotBehavior().install_plotting(str(tmp_path / "plots"))


async def test_without_a_workflow_the_resources_are_not_checked(monkeypatch, tmp_path):
    behavior = _PlotBehavior()
    stand_in_install(monkeypatch, behavior)
    await behavior.install_plotting(str(tmp_path / "plots"))


def test_without_a_workflow_there_are_no_resources_to_check():
    assert _PlotBehavior._configured_resources() is None


async def test_a_path_must_be_one(behavior):
    with pytest.raises(ValueError, match="plot_dir must be a non-empty path"):
        await behavior.install_plotting(" ")


# The drawing task


def test_the_drawing_script(tmp_path):
    script = _PlotBehavior._draw_time.func(
        _PlotBehavior(),
        "/exp/tools/plots",
        {"POSTTWO": "/u/POSTTWO.GrbF06", "POSTPRS": "/u/POST PRS.GrbF06"},
        "/exp/c/plots",
        "/exp/c/.time-0.json",
    )
    assert "export MPLBACKEND=Agg" in script
    assert "export MPLCONFIGDIR=/exp/tools/plots/matplotlib" in script
    assert "export OMP_NUM_THREADS=1" in script
    assert (
        f"{module.sys.executable} -m chiltepin.agents.plots._draw --map-data "
        "/exp/tools/plots/natural_earth --output /exp/c/plots --record "
        "/exp/c/.time-0.json 'POSTPRS=/u/POST PRS.GrbF06' POSTTWO=/u/POSTTWO.GrbF06"
    ) in script


# Drawing the maps


def request(tmp_path, **changes):
    return {
        "upp": str(tmp_path / "upp"),
        "plot_dir": str(tmp_path / "tools" / "plots"),
        "run_dir": str(tmp_path / "plots"),
        **changes,
    }


async def test_the_maps_of_each_time_are_drawn(monkeypatch, behavior, tmp_path):
    upp_run(tmp_path / "upp")
    installs = stand_in_install(monkeypatch, behavior)
    skipped = {"cloudcover_total": "POSTTWO.GrbF00 has no message of tcdc"}
    calls = stand_in_drawing(monkeypatch, behavior, skipped=skipped)
    result = await behavior.plot_upp(request(tmp_path))
    run_dir = tmp_path / "plots"
    assert len(installs) == 2
    # One task of each time, on compute, with its POSTTWO and POSTPRS
    assert [call[1] for call in calls] == [
        {
            "POSTTWO": str(tmp_path / f"upp/POSTTWO.GrbF{hour:02d}"),
            "POSTPRS": str(tmp_path / f"upp/POSTPRS.GrbF{hour:02d}"),
        }
        for hour in (0, 6)
    ]
    assert all(call[0] == str(tmp_path / "tools" / "plots") for call in calls)
    assert all(call[4]["executor"] == ["compute"] for call in calls)
    assert calls[1][4]["stderr"].endswith("/logs/draw-1.stderr")
    assert result == {
        "step": "plots",
        "upp": str(tmp_path / "upp"),
        "upp_md5": module._md5(tmp_path / "upp" / "upp.json"),
        "suite": "thompson",
        "drawing_md5": module.drawing_md5(),
        "outputs": [
            {
                "time": TIMES[0],
                "forecast_hour": 0,
                "images": {"temp_2m": str(run_dir / "temp_2m_f000.png")},
                "skipped": skipped,
            },
            {
                "time": TIMES[1],
                "forecast_hour": 6,
                "images": {"temp_2m": str(run_dir / "temp_2m_f006.png")},
                "skipped": skipped,
            },
        ],
        "run_dir": str(run_dir),
        "record": str(run_dir / "plots.json"),
        "reused": False,
    }
    assert sorted(p.name for p in run_dir.iterdir()) == [
        "logs",
        "plots.json",
        "temp_2m_f000.png",
        "temp_2m_f006.png",
    ]
    record = json.loads((run_dir / "plots.json").read_text())
    assert record == {
        k: v for k, v in result.items() if k not in ("run_dir", "record", "reused")
    }
    # Nothing is left beside run_dir
    assert sorted(p.name for p in tmp_path.iterdir()) == ["plots", "tools", "upp"]


async def test_maps_drawn_are_reused(monkeypatch, behavior, tmp_path):
    upp_run(tmp_path / "upp")
    stand_in_install(monkeypatch, behavior)
    calls = stand_in_drawing(monkeypatch, behavior)
    first = await behavior.plot_upp(request(tmp_path))
    again = await behavior.plot_upp(request(tmp_path))
    assert again["reused"] and again["outputs"] == first["outputs"]
    assert len(calls) == 2
    # Unless asked, or an image is gone, or the drawing changed
    await behavior.plot_upp(request(tmp_path), overwrite=True)
    assert len(calls) == 4
    Path(first["outputs"][0]["images"]["temp_2m"]).unlink()
    assert not (await behavior.plot_upp(request(tmp_path)))["reused"]
    monkeypatch.setattr(module, "drawing_md5", lambda: "other")
    assert not (await behavior.plot_upp(request(tmp_path)))["reused"]
    assert len(calls) == 8


async def test_maps_of_another_upp_run_are_not_reused(monkeypatch, behavior, tmp_path):
    upp_run(tmp_path / "upp")
    stand_in_install(monkeypatch, behavior)
    calls = stand_in_drawing(monkeypatch, behavior)
    await behavior.plot_upp(request(tmp_path))
    record = json.loads((tmp_path / "upp" / "upp.json").read_text())
    record["outputs"] = record["outputs"][:1]
    (tmp_path / "upp" / "upp.json").write_text(json.dumps(record))
    result = await behavior.plot_upp(request(tmp_path))
    assert not result["reused"] and len(result["outputs"]) == 1
    assert len(calls) == 3


@pytest.mark.parametrize(
    "record",
    [
        "not json",
        "[]",
        json.dumps({"step": "plots", "outputs": "none"}),
        json.dumps({"step": "plots", "outputs": [{"images": []}]}),
    ],
)
def test_records_that_are_not_reusable(tmp_path, record):
    path = tmp_path / "plots.json"
    path.write_text(record)
    assert _PlotBehavior._reusable(path, {"step": "plots"}) is None


async def test_a_failed_time_says_why_and_leaves_run_dir(
    monkeypatch, behavior, tmp_path
):
    upp_run(tmp_path / "upp")
    stand_in_install(monkeypatch, behavior)
    stand_in_drawing(monkeypatch, behavior)
    first = await behavior.plot_upp(request(tmp_path))
    stand_in_drawing(monkeypatch, behavior, fail={1: BashExitFailure("draw", 1)})
    with pytest.raises(
        RuntimeError,
        match=r"(?s)Drawing the maps of 2024-06-01T18:00:00Z failed \(exit 1\)\. "
        r"The end of its log:\nTraceback of 1",
    ):
        await behavior.plot_upp(request(tmp_path), overwrite=True)
    # The earlier run is as it was, and nothing is left beside it
    assert (
        json.loads((tmp_path / "plots" / "plots.json").read_text())["outputs"]
        == (first["outputs"])
    )
    assert sorted(p.name for p in tmp_path.iterdir()) == ["plots", "tools", "upp"]


async def test_a_lost_task_says_why(monkeypatch, behavior, tmp_path):
    upp_run(tmp_path / "upp")
    stand_in_install(monkeypatch, behavior)
    stand_in_drawing(monkeypatch, behavior, fail={0: OSError("worker lost")})
    with pytest.raises(
        RuntimeError,
        match="Drawing the maps of 2024-06-01T12:00:00Z failed: OSError: worker lost",
    ):
        await behavior.plot_upp(request(tmp_path))
    assert not (tmp_path / "plots").exists()


async def test_a_time_without_maps_fails(monkeypatch, behavior, tmp_path):
    upp_run(tmp_path / "upp")
    stand_in_install(monkeypatch, behavior)
    skipped = {f"map{n}": f"POSTTWO.GrbF06 has no message of f{n}" for n in range(4)}
    stand_in_drawing(monkeypatch, behavior, skipped=skipped, none=(1,))
    with pytest.raises(
        RuntimeError,
        match="No map of 2024-06-01T18:00:00Z could be drawn from UPP's files, such "
        "as map0: POSTTWO.GrbF06 has no message of f0; map1: .*; map2: [^;]*$",
    ):
        await behavior.plot_upp(request(tmp_path))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["tools", "upp"]


def test_a_log_that_was_not_written(tmp_path):
    assert module._tail(tmp_path / "none") == f"({tmp_path / 'none'} was not written)"


async def test_a_failed_swap_puts_the_earlier_run_back(monkeypatch, behavior, tmp_path):
    upp_run(tmp_path / "upp")
    stand_in_install(monkeypatch, behavior)
    stand_in_drawing(monkeypatch, behavior)
    first = await behavior.plot_upp(request(tmp_path))
    rename = Path.rename

    def failing(self, target):
        if ".new-" in self.name:
            raise OSError("disk full")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", failing)
    with pytest.raises(OSError, match="disk full"):
        await behavior.plot_upp(request(tmp_path), overwrite=True)
    record = json.loads((tmp_path / "plots" / "plots.json").read_text())
    assert record["outputs"] == first["outputs"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["plots", "tools", "upp"]


async def test_a_run_dir_with_something_else_is_not_replaced(
    monkeypatch, behavior, tmp_path
):
    upp_run(tmp_path / "upp")
    (tmp_path / "plots").mkdir()
    (tmp_path / "plots" / "mine.txt").write_text("keep")
    with pytest.raises(FileExistsError, match="not a run of the maps"):
        await behavior.plot_upp(request(tmp_path))
    (tmp_path / "plots" / "mine.txt").unlink()
    stand_in_install(monkeypatch, behavior)
    stand_in_drawing(monkeypatch, behavior)
    # An empty one is used
    assert not (await behavior.plot_upp(request(tmp_path)))["reused"]


@pytest.mark.parametrize(
    "change",
    [
        lambda d: (d / "upp.json").unlink(),
        lambda d: (d / "upp.json").write_text("{"),
        lambda d: (d / "upp.json").write_text(json.dumps({"suite": "x"})),
    ],
)
async def test_maps_need_a_run_of_upp(behavior, tmp_path, change):
    change(upp_run(tmp_path / "upp"))
    with pytest.raises(ValueError, match="has no run of UPP. Run UPP first"):
        await behavior.plot_upp(request(tmp_path))


async def test_maps_need_upp_s_files(behavior, tmp_path):
    upp_run(tmp_path / "upp")
    (tmp_path / "upp" / "POSTPRS.GrbF06").unlink()
    with pytest.raises(
        ValueError, match=r"missing some of its files, such as .*POSTPRS"
    ):
        await behavior.plot_upp(request(tmp_path))


async def test_maps_need_a_file_of_each_time(behavior, tmp_path):
    upp_run(tmp_path / "upp", files=())
    with pytest.raises(ValueError, match="missing some of its files"):
        await behavior.plot_upp(request(tmp_path))


async def test_a_time_with_only_some_of_the_files_is_drawn(
    monkeypatch, behavior, tmp_path
):
    upp_run(tmp_path / "upp", files=("POSTTWO",))
    stand_in_install(monkeypatch, behavior)
    calls = stand_in_drawing(monkeypatch, behavior)
    await behavior.plot_upp(request(tmp_path))
    assert set(calls[0][1]) == {"POSTTWO"}


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (("not a dict",), "The request must be a dict, got str"),
        (({"upp": "/u", "other": 1},), "Unknown request keys: other. Valid keys"),
        (({"upp": " "},), "upp must be a non-empty path"),
        (({"upp": "/u", "plot_dir": 1},), "plot_dir must be a non-empty path"),
        (({"upp": "/u", "plot_dir": "/p"},), "run_dir must be a non-empty path"),
        (({}, "yes"), "overwrite must be True or False"),
    ],
)
async def test_invalid_requests_are_refused(behavior, arguments, message):
    with pytest.raises(ValueError, match=message):
        await behavior.plot_upp(*arguments)


async def test_drawing_needs_service_and_compute(monkeypatch, tmp_path):
    upp_run(tmp_path / "upp")
    monkeypatch.setattr(
        _PlotBehavior, "_configured_resources", staticmethod(lambda: {"service"})
    )
    with pytest.raises(RuntimeError, match="Drawing maps needs the resource 'compute'"):
        await _PlotBehavior().plot_upp(request(tmp_path))
