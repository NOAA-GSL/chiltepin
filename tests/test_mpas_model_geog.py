# SPDX-License-Identifier: Apache-2.0
"""Tests of the MPAS model agent's GEOG data install, with its task stood in.

The task's script is also run, in a temporary directory, with a stand-in for
``wget`` and small datasets in place of UCAR's.
"""

import asyncio
import hashlib
import io
import subprocess
import tarfile
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import Mock

import pytest
from parsl.app.errors import BashExitFailure

from chiltepin.agents.mpas import ModelAgent
from chiltepin.agents.mpas.model import _ModelBehavior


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
        _ModelBehavior,
        "_configured_resources",
        staticmethod(lambda: {"service", "compute", "mpi"}),
    )
    return _ModelBehavior()


def test_the_launch_setting_for_ranks_per_node():
    assert _ModelBehavior().ranks_per_node is None
    assert _ModelBehavior(ranks_per_node=4).ranks_per_node == 4
    for bad in (0, -1, True, 2.5, "4"):
        with pytest.raises(ValueError, match="ranks_per_node must be a positive"):
            _ModelBehavior(ranks_per_node=bad)


def test_the_datasets_are_pinned():
    datasets = _ModelBehavior._GEOG_DATASETS
    assert list(datasets) == [
        "mpas_static",
        "modis_landuse_20class_15s",
        "bnu_soiltype_top",
        "topo_ugwp",
        "ugwp_limb_tau",
    ]
    assert all(len(spec["sha256"]) == 64 for spec in datasets.values())
    assert datasets["mpas_static"]["strip"] == 1


# Small stand-ins for the datasets, with the layouts of UCAR's tarballs
def make_tarball(path, mode, members):
    with tarfile.open(path, mode) as archive:
        for name, text in members.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))


FAKE_WGET = """#!/bin/bash
# Stands in for wget: copies the file the URL names
while [ "$#" -gt 0 ]; do
    case "$1" in
        -O) out="$2"; shift 2 ;;
        -T|-t) shift 2 ;;
        -nv) shift ;;
        *) url="$1"; shift ;;
    esac
done
echo "$url" >> "$FAKE_LOG"
cp "$FAKE_FILES/$(basename "$url")" "$out"
"""


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Return the stand-in datasets, and a PATH with a stand-in wget first."""
    files = tmp_path / "files"
    files.mkdir()
    make_tarball(
        files / "static.tar.bz2",
        "w:bz2",
        {
            "mpas_static/topo/index": "topo",
            "mpas_static/topo/data": "data",
            "mpas_static/._topo": "junk",
        },
    )
    make_tarball(
        files / "ugwp.tar.gz",
        "w:gz",
        {"topo_ugwp_30s/index": "30s", "topo_ugwp_2.5m/index": "2.5m"},
    )
    (files / "limb.nc").write_text("limb")
    datasets = {
        "mpas_static": {
            "file": "static.tar.bz2",
            "strip": 1,
            "provides": ("topo",),
        },
        "topo_ugwp": {
            "file": "ugwp.tar.gz",
            "strip": 0,
            "provides": ("topo_ugwp_2.5m", "topo_ugwp_30s"),
        },
        "ugwp_limb_tau": {
            "file": "limb.nc",
            "strip": 0,
            "provides": ("limb.nc",),
        },
    }
    for spec in datasets.values():
        spec["sha256"] = sha256(files / spec["file"])
    monkeypatch.setattr(_ModelBehavior, "_GEOG_DATASETS", datasets)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "wget").write_text(FAKE_WGET)
    (bin_dir / "wget").chmod(0o755)
    log = tmp_path / "calls.log"
    log.write_text("")
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "FAKE_LOG": str(log),
        "FAKE_FILES": str(files),
    }
    return {"env": env, "log": log, "datasets": datasets, "files": files}


def run_download(behavior, sandbox, geog, names):
    script = _ModelBehavior._download_geog.func(behavior, str(geog), names)
    return subprocess.run(
        ["bash", "-c", script], env=sandbox["env"], capture_output=True, text=True
    )


def test_the_script_downloads_checks_and_unpacks_each_dataset(sandbox, tmp_path):
    geog = tmp_path / "geog data"
    done = run_download(
        _ModelBehavior(), sandbox, geog, ["mpas_static", "topo_ugwp", "ugwp_limb_tau"]
    )
    assert done.returncode == 0, done.stderr
    # The first leading directory is removed, and the file's own are not
    assert (geog / "topo" / "index").read_text() == "topo"
    assert (geog / "topo" / "data").is_file()
    assert (geog / "topo_ugwp_30s" / "index").is_file()
    assert (geog / "limb.nc").read_text() == "limb"
    # Mac resource forks are not unpacked, and no download or marker is left
    assert sorted(path.name for path in geog.iterdir()) == [
        ".installed",
        "limb.nc",
        "topo",
        "topo_ugwp_2.5m",
        "topo_ugwp_30s",
    ]
    lines = (geog / ".installed").read_text().splitlines()
    datasets = sandbox["datasets"]
    assert lines == [
        f"{name} sha256 {datasets[name]['sha256']}"
        for name in ("mpas_static", "topo_ugwp", "ugwp_limb_tau")
    ]
    urls = sandbox["log"].read_text().split()
    assert urls == [
        f"https://www2.mmm.ucar.edu/projects/mpas/{datasets[name]['file']}"
        for name in ("mpas_static", "topo_ugwp", "ugwp_limb_tau")
    ]


def test_the_script_lists_a_dataset_once(sandbox, tmp_path):
    for _ in range(2):
        done = run_download(_ModelBehavior(), sandbox, tmp_path, ["ugwp_limb_tau"])
        assert done.returncode == 0, done.stderr
    assert (tmp_path / ".installed").read_text().count("ugwp_limb_tau") == 1


def test_a_download_with_another_checksum_fails_and_is_removed(sandbox, tmp_path):
    (sandbox["files"] / "ugwp.tar.gz").write_bytes(b"not the file")
    geog = tmp_path / "geog"
    done = run_download(_ModelBehavior(), sandbox, geog, ["ugwp_limb_tau", "topo_ugwp"])
    assert done.returncode == 1
    assert "ugwp.tar.gz has SHA-256" in done.stderr
    # What was unpacked before is listed, and the failure leaves the marker
    assert (geog / ".installed").read_text().startswith("ugwp_limb_tau ")
    assert "topo_ugwp" not in (geog / ".installed").read_text()
    assert (geog / ".downloading").exists()
    assert not (geog / ".download.ugwp.tar.gz").exists()
    assert not (geog / "topo_ugwp_30s").exists()


def test_a_directory_is_missing_what_it_does_not_have(behavior, sandbox, tmp_path):
    names = ["mpas_static", "topo_ugwp", "ugwp_limb_tau"]
    assert behavior._geog_missing(tmp_path / "none", names) == names
    # A site's copy, with no markers, has what its files are
    site = tmp_path / "site"
    (site / "topo").mkdir(parents=True)
    (site / "topo" / "index").write_text("")
    (site / "limb.nc").write_text("")
    (site / "topo_ugwp_30s").mkdir()
    (site / "topo_ugwp_30s" / "index").write_text("")
    assert behavior._geog_missing(site, names) == ["topo_ugwp"]
    # A directory with no index is not a dataset
    (site / "topo_ugwp_2.5m").mkdir()
    assert behavior._geog_missing(site, names) == ["topo_ugwp"]
    (site / "topo_ugwp_2.5m" / "index").write_text("")
    assert behavior._geog_missing(site, names) == []
    # After an interrupted download, only the datasets it finished are there
    (site / ".downloading").write_text("")
    (site / ".installed").write_text("mpas_static sha256 abc\nugwp_limb_tau sha256 d\n")
    assert behavior._geog_missing(site, names) == ["topo_ugwp"]


def stand_in_download(monkeypatch, behavior, sandbox, error=None, make=True):
    calls = []

    def download(geog_dir, names, **kwargs):
        calls.append((geog_dir, names, kwargs))
        if make and error is None:
            done = run_download(behavior, sandbox, Path(geog_dir), names)
            assert done.returncode == 0, done.stderr
        return done_future(error=error)

    monkeypatch.setattr(behavior, "_download_geog", Mock(side_effect=download))
    return calls


async def test_missing_datasets_are_downloaded_on_service(
    monkeypatch, behavior, sandbox, tmp_path
):
    geog = tmp_path / "geog"
    calls = stand_in_download(monkeypatch, behavior, sandbox)
    result = await behavior.install_geog(str(geog))
    assert result == {"geog_dir": str(geog), "datasets": ["mpas_static"]}
    ((directory, names, kwargs),) = calls
    assert (directory, names) == (str(geog), ["mpas_static"])
    assert kwargs["executor"] == ["service"]
    assert kwargs["stdout"] == str(geog / "logs" / "geog_download.stdout")
    assert kwargs["stderr"] == str(geog / "logs" / "geog_download.stderr")
    # What is there is not downloaded again, and adding one gets only that one
    assert await behavior.install_geog(str(geog)) == result
    assert len(calls) == 1
    # The datasets keep the order the agent lists them in
    both = await behavior.install_geog(
        str(geog), ("ugwp_limb_tau", "topo_ugwp", "topo_ugwp")
    )
    assert both["datasets"] == ["mpas_static", "topo_ugwp", "ugwp_limb_tau"]
    assert calls[1][1] == ["topo_ugwp", "ugwp_limb_tau"]


@pytest.mark.parametrize(
    "datasets", ["topo_ugwp", ["nope"], [1], 5, ["mpas_static"], {"topo_ugwp"}]
)
async def test_datasets_must_be_the_optional_ones(behavior, tmp_path, datasets):
    with pytest.raises(ValueError, match="datasets must be a list of names from"):
        await behavior.install_geog(str(tmp_path), datasets)


async def test_the_data_directory_must_be_a_path(behavior):
    with pytest.raises(ValueError, match="geog_dir must be a non-empty path"):
        await behavior.install_geog("")


async def test_downloading_needs_service(monkeypatch, behavior, sandbox, tmp_path):
    calls = stand_in_download(monkeypatch, behavior, sandbox)
    monkeypatch.setattr(
        _ModelBehavior, "_configured_resources", staticmethod(lambda: {"compute"})
    )
    with pytest.raises(RuntimeError, match="Installing GEOG data needs the resource"):
        await behavior.install_geog(str(tmp_path / "geog"))
    assert calls == []


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (BashExitFailure("download", 8), r"download failed \(exit 8\), see .*stderr"),
        (OSError("no space"), "download failed: no space"),
    ],
)
async def test_a_failed_download_says_where_its_log_is(
    monkeypatch, behavior, sandbox, tmp_path, error, message
):
    stand_in_download(monkeypatch, behavior, sandbox, error=error)
    with pytest.raises(RuntimeError, match=message):
        await behavior.install_geog(str(tmp_path / "geog"))


async def test_a_download_that_leaves_a_dataset_out_fails(
    monkeypatch, behavior, sandbox, tmp_path
):
    stand_in_download(monkeypatch, behavior, sandbox, make=False)
    with pytest.raises(RuntimeError, match=r"finished but .* lacks mpas_static"):
        await behavior.install_geog(str(tmp_path / "geog"))


async def test_concurrent_installs_of_one_directory_download_once(
    monkeypatch, behavior, sandbox, tmp_path
):
    calls = stand_in_download(monkeypatch, behavior, sandbox)
    results = await asyncio.gather(
        *[behavior.install_geog(str(tmp_path / "geog")) for _ in range(3)]
    )
    assert len({result["geog_dir"] for result in results}) == 1
    assert len(calls) == 1


def test_the_agent_has_the_actions():
    assert hasattr(ModelAgent, "install_geog") and hasattr(ModelAgent, "make_static")
