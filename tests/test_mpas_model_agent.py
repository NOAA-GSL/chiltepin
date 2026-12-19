# SPDX-License-Identifier: Apache-2.0
"""Tests of the MPAS model agent's actions, with its tasks stood in.

The scripts of its download and build tasks are also run, in a temporary
directory, with stand-ins for ``wget`` and ``cmake``.
"""

import asyncio
import io
import pickle
import subprocess
import tarfile
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import Mock

import pytest
from parsl.app.errors import BashExitFailure

from chiltepin.agents.mpas import ModelAgent, _forecast, _variables
from chiltepin.agents.mpas import model as module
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
        staticmethod(lambda: {"service", "compute"}),
    )
    return _ModelBehavior()


PROGRAMS = {"init_atmosphere": "mpas_init_atmosphere", "atmosphere": "mpas_atmosphere"}


def installed(mpas_dir, version="8.4.2", programs=("init_atmosphere", "atmosphere")):
    """Make what a finished MPAS build leaves, and return its prefix."""
    prefix = Path(mpas_dir) / version
    (prefix / "bin").mkdir(parents=True, exist_ok=True)
    for name in programs:
        program = prefix / "bin" / PROGRAMS[name]
        program.write_text("#!/bin/sh\n")
        program.chmod(0o755)
    (prefix / ".installed").write_text("MPAS 8.4.2\n")
    (prefix / _variables.REGISTRY).parent.mkdir(parents=True, exist_ok=True)
    (prefix / _variables.REGISTRY).write_text("<registry/>")
    return prefix


def stand_in_builds(monkeypatch, behavior, mpas_dir, fail=None, make=True):
    """Replace the download and build tasks, which make an install unless told not to."""
    calls = []

    def download(directory, **kwargs):
        calls.append(("download", directory, kwargs))
        return done_future(error=fail.get("download") if fail else None)

    def build(directory, **kwargs):
        calls.append(("build", directory, kwargs))
        if make and not (fail and "build" in fail):
            installed(directory)
        return done_future(error=fail.get("build") if fail else None)

    monkeypatch.setattr(behavior, "_download_mpas", Mock(side_effect=download))
    monkeypatch.setattr(behavior, "_build_mpas", Mock(side_effect=build))
    return calls


def test_the_agent_is_exported():
    import chiltepin.agents.mpas as mpas

    assert mpas.ModelAgent is ModelAgent
    assert not hasattr(mpas, "ModelBehavior")
    assert not hasattr(mpas, "_ModelBehavior")


def test_the_behavior_s_settings():
    behavior = _ModelBehavior()
    assert (behavior.mpas_version, behavior.build_jobs) == ("8.4.2", 4)
    other = _ModelBehavior(mpas_version="9.0", build_jobs=16)
    assert (other.mpas_version, other.build_jobs) == ("9.0", 16)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"mpas_version": "latest"}, "mpas_version must be a release number from 8.0"),
        ({"mpas_version": "8"}, "mpas_version must be a release number from 8.0"),
        ({"mpas_version": "7.3"}, "mpas_version must be a release number from 8.0"),
        ({"mpas_version": "08.4.2"}, "mpas_version must be a release number from 8.0"),
        ({"mpas_version": "8.4.2.1"}, "mpas_version must be a release number from 8.0"),
        ({"mpas_version": 8.4}, "mpas_version must be a release number from 8.0"),
        ({"build_jobs": 0}, "build_jobs must be a whole number from 1 to 64"),
        ({"build_jobs": True}, "build_jobs must be"),
        ({"build_jobs": 65}, "build_jobs must be"),
    ],
)
def test_invalid_settings_are_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        _ModelBehavior(**kwargs)


# The scripts of the install tasks

FAKE_WGET = """#!/bin/bash
# Stands in for wget: writes the tarball of the URL's repository
while [ "$#" -gt 0 ]; do
    case "$1" in
        -O) out="$2"; shift 2 ;;
        -T|-t) shift 2 ;;
        *) url="$1"; shift ;;
    esac
done
echo "$url" >> "$FAKE_LOG"
case "$url" in
    *MPAS-Model*) cp "$FAKE_TARBALLS/model.tar.gz" "$out" ;;
    *MPAS-Data*) cp "$FAKE_TARBALLS/data.tar.gz" "$out" ;;
    *) exit 8 ;;
esac
"""

FAKE_CMAKE = """#!/bin/bash
# Stands in for cmake: leaves what cmake leaves, and installs the programs
echo "$@" >> "$FAKE_LOG"
case "$1" in
    -S)
        for arg in "$@"; do
            case "$arg" in -DCMAKE_INSTALL_PREFIX=*) prefix="${arg#*=}" ;; esac
        done
        mkdir -p _build/CMakeFiles/3.99.0
        echo "$prefix" > _build/prefix
        for lang in C Fortran; do
            [ "$lang" != "${FAKE_NO_COMPILER:-}" ] || continue
            cat > _build/CMakeFiles/3.99.0/CMake${lang}Compiler.cmake <<EOF2
set(CMAKE_${lang}_COMPILER "/opt/gnu/bin/${lang}")
set(CMAKE_${lang}_COMPILER_ID "GNU")
set(CMAKE_${lang}_COMPILER_VERSION "13.4.0")
EOF2
            [ -z "${FAKE_NO_VERSION:-}" ] || sed -i '/_VERSION/d' _build/CMakeFiles/3.99.0/CMake${lang}Compiler.cmake
        done
        ;;
    --build)
        [ -z "${FAKE_BUILD_FAILS:-}" ] || exit 2
        # What the build leaves in its tree, that the install does not copy
        if [ -z "${FAKE_NO_REGISTRY:-}" ]; then
            mkdir -p _build/src/core_atmosphere _build/src/core_init_atmosphere
            echo "<registry core='atmosphere'/>" > _build/src/core_atmosphere/Registry_processed.xml
            echo "<registry core='init_atmosphere'/>" > _build/src/core_init_atmosphere/Registry_processed.xml
        fi
        ;;
    --install)
        prefix=$(cat _build/prefix)
        mkdir -p "$prefix/bin"
        for program in ${FAKE_INSTALLS:-mpas_init_atmosphere mpas_atmosphere}; do
            touch "$prefix/bin/$program"
            chmod +x "$prefix/bin/$program"
        done
        ;;
esac
"""


FAKE_GIT = """#!/bin/bash
# Stands in for git: the commit of any directory
[ "$1 $3 $4" = "-C rev-parse HEAD" ] || exit 9
echo "commit-of-$(basename "$2")"
"""

FAKE_CHECKOUT = """#!/bin/bash
# Stands in for MPAS's checkout_externals: clones the externals where it runs
echo "checkout_externals $* in $(basename "$(pwd)")" >> "$FAKE_LOG"
[ -z "${FAKE_CHECKOUT_FAILS:-}" ] || exit 3
for path in physics_mmm physics_noaa/UGWP; do
    mkdir -p "$path"
    [ -n "${FAKE_NO_GIT_DIR:-}" ] || mkdir "$path/.git"
done
"""


def tarball(path, top, files):
    """Write a tarball of GitHub's layout: files under one top directory.

    A file is its text, or its text and its mode.
    """
    with tarfile.open(path, "w:gz") as archive:
        for name, content in files.items():
            text, mode = content if isinstance(content, tuple) else (content, 0o644)
            data = text.encode()
            info = tarfile.TarInfo(f"{top}/{name}")
            info.size = len(data)
            info.mode = mode
            archive.addfile(info, io.BytesIO(data))


@pytest.fixture
def sandbox(tmp_path):
    """Return a directory with stand-ins for wget, git and cmake first on the PATH."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, text in (("wget", FAKE_WGET), ("git", FAKE_GIT), ("cmake", FAKE_CMAKE)):
        (bin_dir / name).write_text(text)
        (bin_dir / name).chmod(0o755)
    tarballs = tmp_path / "tarballs"
    tarballs.mkdir()
    tarball(
        tarballs / "model.tar.gz",
        "MPAS-Model-8.9.9",
        {
            "CMakeLists.txt": "model",
            "src/core_atmosphere/Externals.cfg": (
                "[MMM-physics]\nlocal_path = ./physics_mmm\nprotocol = git\n"
                "[GSL_UGWP]\nlocal_path = ./physics_noaa/UGWP\nprotocol = git\n"
                "[externals_description]\nschema_version = 1.0.0\n"
            ),
            "src/core_atmosphere/physics/README": "physics",
            "src/core_atmosphere/tools/manage_externals/checkout_externals": (
                FAKE_CHECKOUT,
                0o755,
            ),
        },
    )
    tarball(tarballs / "data.tar.gz", "MPAS-Data-8.0", {"atmosphere/a": "data"})
    log = tmp_path / "calls.log"
    log.write_text("")
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "FAKE_LOG": str(log),
        "FAKE_TARBALLS": str(tarballs),
    }
    return {"root": tmp_path / "mpas", "env": env, "log": log, "tarballs": tarballs}


def run_script(script, env, cwd):
    return subprocess.run(
        ["bash", "-c", script], env=env, cwd=cwd, capture_output=True, text=True
    )


def sha256(path):
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_the_download_script_gets_the_source_and_data_of_the_major_version(
    sandbox, tmp_path
):
    behavior = _ModelBehavior(mpas_version="8.9.9")
    script = _ModelBehavior._download_mpas.func(behavior, str(sandbox["root"]))
    done = run_script(script, sandbox["env"], tmp_path)
    assert done.returncode == 0, done.stderr
    root = sandbox["root"]
    assert (root / "src-8.9.9" / "CMakeLists.txt").read_text() == "model"
    assert (root / "data-8.9.9" / "atmosphere" / "a").read_text() == "data"
    assert (root / "src-8.9.9.sha256").read_text().strip() == sha256(
        sandbox["tarballs"] / "model.tar.gz"
    )
    assert (root / "data-8.9.9.sha256").read_text().strip() == sha256(
        sandbox["tarballs"] / "data.tar.gz"
    )
    core = root / "src-8.9.9" / "src" / "core_atmosphere"
    calls = sandbox["log"].read_text().splitlines()
    assert calls == [
        "https://github.com/MPAS-Dev/MPAS-Model/archive/refs/tags/v8.9.9.tar.gz",
        "https://github.com/MPAS-Dev/MPAS-Data/archive/refs/tags/v8.0.tar.gz",
        f"checkout_externals --externals {core}/Externals.cfg in physics",
    ]
    # The externals are there, and their commits recorded
    assert (core / "physics" / "physics_mmm").is_dir()
    assert (core / "physics" / "physics_noaa" / "UGWP").is_dir()
    assert (root / "externals-8.9.9.txt").read_text().splitlines() == [
        "physics_mmm commit-of-physics_mmm",
        "physics_noaa/UGWP commit-of-UGWP",
    ]
    # The build's checkout_externals does nothing, so it needs no network or git
    checkout = core / "tools" / "manage_externals" / "checkout_externals"
    assert checkout.read_text() == "#!/bin/sh\nexit 0\n"
    assert subprocess.run([str(checkout)], cwd=tmp_path, env={}).returncode == 0
    assert sandbox["log"].read_text().splitlines() == calls
    # Again, it starts from nothing
    (root / "src-8.9.9" / "stale").write_text("")
    assert run_script(script, sandbox["env"], tmp_path).returncode == 0
    assert not (root / "src-8.9.9" / "stale").exists()


def test_the_download_script_checks_the_checksum_of_a_known_release(
    monkeypatch, sandbox, tmp_path
):
    behavior = _ModelBehavior(mpas_version="8.9.9")
    root = sandbox["root"]
    monkeypatch.setitem(
        _ModelBehavior._SOURCE_SHA256,
        "8.9.9",
        sha256(sandbox["tarballs"] / "model.tar.gz"),
    )
    script = _ModelBehavior._download_mpas.func(behavior, str(root))
    assert run_script(script, sandbox["env"], tmp_path).returncode == 0
    monkeypatch.setitem(_ModelBehavior._SOURCE_SHA256, "8.9.9", "0" * 64)
    script = _ModelBehavior._download_mpas.func(behavior, str(root))
    done = run_script(script, sandbox["env"], tmp_path)
    assert done.returncode == 1
    assert "not the expected " + "0" * 64 in done.stderr
    # What failed the check is not unpacked
    assert list((root / "src-8.9.9").iterdir()) == []


def test_the_download_script_fails_if_the_externals_cannot_be_checked_out(
    sandbox, tmp_path
):
    script = _ModelBehavior._download_mpas.func(
        _ModelBehavior(mpas_version="8.9.9"), str(sandbox["root"])
    )
    env = {**sandbox["env"], "FAKE_CHECKOUT_FAILS": "1"}
    assert run_script(script, env, tmp_path).returncode == 3
    # MPAS's own script is kept, and nothing is recorded as checked out
    root = sandbox["root"]
    checkout = (
        root / "src-8.9.9/src/core_atmosphere/tools/manage_externals/checkout_externals"
    )
    assert checkout.read_text() == FAKE_CHECKOUT
    assert not (root / "externals-8.9.9.txt").exists()


def test_the_download_script_fails_if_an_external_is_not_a_git_checkout(
    sandbox, tmp_path
):
    script = _ModelBehavior._download_mpas.func(
        _ModelBehavior(mpas_version="8.9.9"), str(sandbox["root"])
    )
    env = {**sandbox["env"], "FAKE_NO_GIT_DIR": "1"}
    done = run_script(script, env, tmp_path)
    assert done.returncode == 1
    assert "left no git checkout in" in done.stderr and "physics_mmm" in done.stderr
    # Not the commit of a repository around it
    assert (sandbox["root"] / "externals-8.9.9.txt").read_text() == ""


def test_the_download_script_fails_if_a_download_does(sandbox, tmp_path):
    script = _ModelBehavior._download_mpas.func(
        _ModelBehavior(mpas_version="8.9.9"), str(sandbox["root"])
    ).replace("MPAS-Model", "Elsewhere")
    assert run_script(script, sandbox["env"], tmp_path).returncode == 8


def test_the_download_script_pins_the_release_this_agent_defaults_to():
    script = _ModelBehavior._download_mpas.func(_ModelBehavior(), "/exp/tools/mpas")
    assert _ModelBehavior._SOURCE_SHA256["8.4.2"] in script
    assert "source=/exp/tools/mpas/src-8.4.2" in script
    assert "data=/exp/tools/mpas/data-8.4.2" in script
    assert "externals=/exp/tools/mpas/externals-8.4.2.txt" in script
    quoted = _ModelBehavior._download_mpas.func(_ModelBehavior(), "/exp dir/mpas")
    assert "source='/exp dir/mpas/src-8.4.2'" in quoted
    assert "externals='/exp dir/mpas/externals-8.4.2.txt'" in quoted


def make_sources(sandbox, version="8.9.9"):
    """Make what the download leaves for the build."""
    root = sandbox["root"]
    (root / f"src-{version}").mkdir(parents=True)
    (root / f"data-{version}").mkdir()
    (root / f"src-{version}.sha256").write_text("aaa\n")
    (root / f"data-{version}.sha256").write_text("bbb\n")
    (root / f"externals-{version}.txt").write_text(
        "physics_mmm aaa111\nphysics_noaa/UGWP bbb222\n"
    )
    return root


def test_the_build_script_builds_both_cores_and_marks_the_install(sandbox, tmp_path):
    root = make_sources(sandbox)
    behavior = _ModelBehavior(mpas_version="8.9.9", build_jobs=3)
    script = _ModelBehavior._build_mpas.func(behavior, str(root))
    done = run_script(script, sandbox["env"], tmp_path)
    assert done.returncode == 0, done.stderr
    prefix = root / "8.9.9"
    calls = sandbox["log"].read_text().splitlines()
    assert calls == [
        f"-S . -B _build -DCMAKE_INSTALL_PREFIX={prefix} "
        "-DMPAS_CORES=atmosphere;init_atmosphere "
        f"-DFETCHCONTENT_SOURCE_DIR_MPAS_DATA={root}/data-8.9.9 "
        "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
        "--build _build -j 3",
        "--install _build",
    ]
    # Marked complete with what it was built from and with, and tidied up
    assert (prefix / ".installed").read_text().splitlines() == [
        "MPAS 8.9.9",
        "sha256 aaa",
        "data sha256 bbb",
        "external physics_mmm aaa111",
        "external physics_noaa/UGWP bbb222",
        "fortran GNU 13.4.0 /opt/gnu/bin/Fortran",
        "c GNU 13.4.0 /opt/gnu/bin/C",
    ]
    assert not (prefix / ".installed.tmp").exists()
    assert sorted(path.name for path in root.iterdir()) == ["8.9.9"]
    assert _ModelBehavior._executables(prefix) is not None
    # The atmosphere core's Registry, which has the variables this MPAS has, is kept
    assert (prefix / _variables.REGISTRY).read_text() == (
        "<registry core='atmosphere'/>\n"
    )


def test_a_build_that_leaves_no_registry_is_not_marked(sandbox, tmp_path):
    root = make_sources(sandbox)
    env = {**sandbox["env"], "FAKE_NO_REGISTRY": "1"}
    script = _ModelBehavior._build_mpas.func(
        _ModelBehavior(mpas_version="8.9.9"), str(root)
    )
    done = run_script(script, env, tmp_path)
    assert done.returncode == 1
    assert "The build made no Registry_processed.xml for atmosphere" in done.stderr
    assert not (root / "8.9.9" / ".installed").exists()
    assert (root / "src-8.9.9").is_dir()


def test_an_install_that_kept_no_registry_is_built_again(tmp_path):
    prefix = installed(tmp_path / "mpas")
    assert _ModelBehavior._executables(prefix) is not None
    (prefix / _variables.REGISTRY).unlink()
    assert _ModelBehavior._executables(prefix) is None


FAKE_BUILD_TABLES = """#!/bin/bash
# Stands in for mpas_atmosphere_build_tables: writes the tables it is told to
for table in $TABLES; do echo table > "$table"; done
"""


@pytest.mark.parametrize("missing", [False, True])
def test_the_thompson_tables_script_makes_them_beside_the_install(tmp_path, missing):
    prefix = tmp_path / "mpas" / "8.4.2"
    share = prefix / "share" / "MPAS" / "core_atmosphere"
    share.mkdir(parents=True)
    (prefix / "bin").mkdir()
    program = prefix / "bin" / "mpas_atmosphere_build_tables"
    program.write_text(FAKE_BUILD_TABLES)
    program.chmod(0o755)
    tables = list(_forecast.THOMPSON_TABLES)
    made = tables[1:] if missing else tables
    script = _ModelBehavior._thompson_tables.func(_ModelBehavior(), str(prefix))
    done = run_script(
        script, {"PATH": "/usr/bin:/bin", "TABLES": " ".join(made)}, tmp_path
    )
    if missing:
        assert done.returncode == 1
        assert f"made no {tables[0]}" in done.stderr
        assert not any((share / name).exists() for name in tables)
    else:
        assert done.returncode == 0, done.stderr
        assert all((share / name).read_text() == "table\n" for name in tables)
    # The directory it made them in is gone either way
    assert sorted(path.name for path in (tmp_path / "mpas").iterdir()) == ["8.4.2"]


def test_the_build_script_starts_from_an_empty_prefix(sandbox, tmp_path):
    root = make_sources(sandbox)
    (root / "8.9.9" / "bin").mkdir(parents=True)
    (root / "8.9.9" / "bin" / "left_over").write_text("")
    script = _ModelBehavior._build_mpas.func(
        _ModelBehavior(mpas_version="8.9.9"), str(root)
    )
    assert run_script(script, sandbox["env"], tmp_path).returncode == 0
    assert not (root / "8.9.9" / "bin" / "left_over").exists()


def test_a_build_that_installs_too_little_is_not_marked_and_keeps_its_source(
    sandbox, tmp_path
):
    root = make_sources(sandbox)
    env = {**sandbox["env"], "FAKE_INSTALLS": "mpas_init_atmosphere"}
    script = _ModelBehavior._build_mpas.func(
        _ModelBehavior(mpas_version="8.9.9"), str(root)
    )
    done = run_script(script, env, tmp_path)
    assert done.returncode == 1
    assert "The build installed no mpas_atmosphere in" in done.stderr
    assert not (root / "8.9.9" / ".installed").exists()
    assert (root / "src-8.9.9").is_dir()


@pytest.mark.parametrize(
    "fake",
    [{"FAKE_NO_COMPILER": "Fortran"}, {"FAKE_NO_VERSION": "1"}],
)
def test_a_build_without_a_compiler_record_is_not_marked(sandbox, tmp_path, fake):
    root = make_sources(sandbox)
    script = _ModelBehavior._build_mpas.func(
        _ModelBehavior(mpas_version="8.9.9"), str(root)
    )
    done = run_script(script, {**sandbox["env"], **fake}, tmp_path)
    assert done.returncode == 1
    assert "does not name the" in done.stderr or "No such file" in done.stderr
    assert not (root / "8.9.9" / ".installed").exists()
    assert (root / "src-8.9.9").is_dir()


def test_a_build_that_fails_is_not_marked_and_keeps_its_source(sandbox, tmp_path):
    root = make_sources(sandbox)
    env = {**sandbox["env"], "FAKE_BUILD_FAILS": "1"}
    script = _ModelBehavior._build_mpas.func(
        _ModelBehavior(mpas_version="8.9.9"), str(root)
    )
    assert run_script(script, env, tmp_path).returncode == 2
    assert not (root / "8.9.9" / ".installed").exists()
    assert (root / "src-8.9.9").is_dir()


# The install action


async def test_mpas_is_built_on_service_and_compute(monkeypatch, behavior, tmp_path):
    mpas_dir = tmp_path / "mpas"
    calls = stand_in_builds(monkeypatch, behavior, mpas_dir)
    result = await behavior.install_mpas(str(mpas_dir))
    prefix = mpas_dir / "8.4.2"
    assert result == {
        "prefix": str(prefix),
        "init_atmosphere": str(prefix / "bin" / "mpas_init_atmosphere"),
        "atmosphere": str(prefix / "bin" / "mpas_atmosphere"),
    }
    (download, directory, kwargs), build = calls
    assert (download, directory, kwargs["executor"]) == (
        "download",
        str(mpas_dir),
        ["service"],
    )
    assert kwargs["stdout"] == str(mpas_dir / "logs" / "mpas_download.stdout")
    assert build[2]["executor"] == ["compute"]
    assert build[2]["stderr"] == str(mpas_dir / "logs" / "mpas_build.stderr")
    # Built, it is not built again
    assert await behavior.install_mpas(str(mpas_dir)) == result
    assert len(calls) == 2


async def test_an_install_without_both_cores_is_not_one(
    monkeypatch, behavior, tmp_path
):
    installed(tmp_path / "mpas", programs=("init_atmosphere",))
    assert _ModelBehavior._executables(tmp_path / "mpas" / "8.4.2") is None
    calls = stand_in_builds(monkeypatch, behavior, tmp_path / "mpas")
    # Built again, over what was there
    (tmp_path / "mpas" / "8.4.2" / ".installed").unlink()
    await behavior.install_mpas(str(tmp_path / "mpas"))
    assert len(calls) == 2


@pytest.mark.parametrize(
    ("fail", "message"),
    [
        (
            {"download": BashExitFailure("download", 8)},
            r"MPAS download failed \(exit 8\)",
        ),
        (
            {"build": BashExitFailure("build", 2)},
            r"MPAS build failed \(exit 2\), see .*mpas_build.stderr",
        ),
        ({"download": OSError("worker lost")}, "MPAS download failed: worker lost"),
    ],
)
async def test_a_failed_install_says_where_its_log_is(
    monkeypatch, behavior, tmp_path, fail, message
):
    stand_in_builds(monkeypatch, behavior, tmp_path / "mpas", fail=fail)
    with pytest.raises(RuntimeError, match=message):
        await behavior.install_mpas(str(tmp_path / "mpas"))


async def test_a_build_that_installs_no_programs_fails(monkeypatch, behavior, tmp_path):
    stand_in_builds(monkeypatch, behavior, tmp_path / "mpas", make=False)
    with pytest.raises(
        RuntimeError, match="The MPAS build finished but .* lacks its programs"
    ):
        await behavior.install_mpas(str(tmp_path / "mpas"))


async def test_installing_needs_service_and_compute(monkeypatch, behavior, tmp_path):
    calls = stand_in_builds(monkeypatch, behavior, tmp_path / "mpas")
    monkeypatch.setattr(
        _ModelBehavior, "_configured_resources", staticmethod(lambda: {"compute"})
    )
    with pytest.raises(
        RuntimeError, match="Installing MPAS needs the resource 'service'"
    ):
        await behavior.install_mpas(str(tmp_path / "mpas"))
    assert calls == []
    with pytest.raises(ValueError, match="mpas_dir must be a non-empty path"):
        await behavior.install_mpas(" ")


async def test_without_a_workflow_the_resources_are_not_checked(monkeypatch):
    logger = Mock()
    monkeypatch.setattr(module, "logger", logger)
    assert _ModelBehavior._configured_resources() is None
    assert "No workflow is loaded" in logger.warning.call_args.args[0]
    _ModelBehavior()._require_resources("Anything", "compute")


async def test_concurrent_installs_of_one_directory_build_once(
    monkeypatch, behavior, tmp_path
):
    calls = stand_in_builds(monkeypatch, behavior, tmp_path / "mpas")
    results = await asyncio.gather(
        *[behavior.install_mpas(str(tmp_path / "mpas")) for _ in range(3)]
    )
    assert len({result["prefix"] for result in results}) == 1
    assert len(calls) == 2


async def test_the_behavior_is_picklable_while_requests_wait():
    """Task submission pickles the behavior while an install holds its lock."""
    behavior = _ModelBehavior(build_jobs=8)
    lock = behavior._install_locks.setdefault("/exp/tools/mpas/8.4.2", asyncio.Lock())
    await lock.acquire()
    waiter = asyncio.create_task(lock.acquire())
    await asyncio.sleep(0.05)
    restored = pickle.loads(pickle.dumps(behavior))
    assert (restored.mpas_version, restored.build_jobs) == ("8.4.2", 8)
    assert restored._install_locks == {}
    lock.release()
    await waiter
    lock.release()
