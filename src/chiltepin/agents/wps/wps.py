# SPDX-License-Identifier: Apache-2.0
"""Build WPS's ungrib, and run it on a model run's input data."""

import asyncio
import datetime as dt
import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import textwrap
import uuid
from pathlib import Path
from typing import Any

import parsl
from parsl.app.errors import BashExitFailure
from parsl.errors import NoDataFlowKernelError

from chiltepin.agents import agent_action, chiltepin_agent
from chiltepin.agents._parsl import wait_for_task
from chiltepin.agents.wps import _ungrib
from chiltepin.tasks import bash_task, python_task

logger = logging.getLogger(__name__)

# The WPS release built by default, the latest when this was written
WPS_VERSION = "4.7.0"
_VERSION_RE = re.compile(r"[0-9]+(\.[0-9]+){1,2}")
# The keys of a request to run ungrib
REQUEST_KEYS = frozenset(("input_data", "run_dir", "wps_dir", "vtable"))
RECORD = "ungrib.json"
# The CMake compiler settings WPS is built with, in place of configure_new's
CMAKE_SETTINGS = Path(__file__).with_name("cmake")
_HEREDOC = "CHILTEPIN_CMAKE_EOF"


class _WPSBehavior:
    """WPS behavior: building ungrib, and running it on a run's input data.

    ``install_wps()`` builds WPS's ungrib, without WRF, with WPS's CMake build,
    in a directory of an experiment's own. ``run_ungrib()`` runs it, through
    uwtools' ungrib driver, on the GRIB files the input data agent staged for a
    run, and checks it made each intermediate file.
    """

    def __init__(self, wps_version: str = WPS_VERSION, build_jobs: int = 1):
        """Initialize the WPS behavior.

        Parameters
        ----------
        wps_version : str, optional
            The WPS release to build, by default the latest when this was
            written, ``"4.7.0"``
        build_jobs : int, optional
            How many compiles the build runs at once, by default 1. WPS's
            CMake build can fail with more, when two compiles write the same
            Fortran module file at once

        Raises
        ------
        ValueError
            If ``wps_version`` is not a release number, such as ``"4.7.0"``, or
            ``build_jobs`` is not a whole number from 1 to 64.
        """
        if not isinstance(wps_version, str) or not _VERSION_RE.fullmatch(wps_version):
            raise ValueError(
                f"wps_version must be a release number, got {wps_version!r}"
            )
        if (
            isinstance(build_jobs, bool)
            or not isinstance(build_jobs, int)
            or not 1 <= build_jobs <= 64
        ):
            raise ValueError(
                f"build_jobs must be a whole number from 1 to 64, got {build_jobs!r}"
            )
        self.wps_version = wps_version
        self.build_jobs = build_jobs
        # Serializes the builds of each WPS directory
        self._install_locks: dict[str, asyncio.Lock] = {}

    def __getstate__(self) -> dict[str, Any]:
        """Return picklable state for task submission.

        Task methods send ``self`` to workers. A lock with waiting requests cannot
        be pickled, and workers do not need the locks.
        """
        state = self.__dict__.copy()
        del state["_install_locks"]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore state on a worker, with no locks."""
        self.__dict__.update(state)
        self._install_locks = {}

    # Resources

    @staticmethod
    def _configured_resources() -> set | None:
        """Return the names of the resources the workflow defines.

        Returns None if no workflow is loaded in this process, in which case
        the resources cannot be checked and the check is skipped.
        """
        try:
            return set(parsl.dfk().executors)
        except NoDataFlowKernelError:
            logger.warning("No workflow is loaded, so resources are not checked")
            return None

    def _require_resources(self, action: str, *needed: str) -> None:
        """Fail before any work starts if a needed resource is not defined.

        Raises
        ------
        RuntimeError
            If the workflow does not define one of the resources.
        """
        configured = self._configured_resources()
        if configured is None:
            return
        missing = [name for name in needed if name not in configured]
        if missing:
            names = ", ".join(repr(name) for name in missing)
            defined = sorted(name for name in configured if not name.startswith("_"))
            raise RuntimeError(
                f"{action} needs the resource {names}, which the agent's workflow "
                f"configuration does not define. Defined resources: {defined}"
            )

    # Paths

    @staticmethod
    def _path(value: Any, key: str) -> Path:
        """Return a path a request gives, made absolute on the agent.

        Raises
        ------
        ValueError
            If it is not a non-empty string.
        """
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty path, got {value!r}")
        return Path(os.path.abspath(os.path.expanduser(value)))

    def _prefix(self, wps_dir: Path) -> Path:
        """Return the directory this agent's WPS version is installed in."""
        return wps_dir / self.wps_version

    @staticmethod
    def _executable(prefix: Path) -> Path | None:
        """Return the ungrib a finished install has, or None if it has none."""
        if not (prefix / ".installed").is_file():
            return None
        for name in ("ungrib.exe", "ungrib"):
            path = prefix / "bin" / name
            if path.is_file() and os.access(path, os.X_OK):
                return path
        return None

    # Installing

    @bash_task
    def _download_wps(self, wps_dir: str) -> str:
        """Download a WPS release's source, on ``service``, and record its checksum."""
        version = self.wps_version
        source = f"{wps_dir}/src-{version}"
        url = f"https://github.com/wrf-model/WPS/archive/refs/tags/v{version}.tar.gz"
        return textwrap.dedent(
            f"""\
            set -eu -o pipefail
            echo "Started download at $(date)"
            echo "Executing on $(hostname)"
            source={shlex.quote(source)}
            rm -rf "$source"
            mkdir -p "$source"
            cd "$source"
            wget -T 30 -t 3 -O wps.tar.gz {shlex.quote(url)}
            sha256sum wps.tar.gz | cut -d' ' -f1 > ../src-{version}.sha256
            tar --strip-components=1 -xzf wps.tar.gz
            rm wps.tar.gz
            echo "Completed download at $(date)"
            """
        )

    @staticmethod
    def _cmake_settings() -> str:
        """Return shell lines that write the CMake compiler settings into ``$settings``.

        They are the files of ``cmake/`` beside this module, written by the
        build script itself, since the ``compute`` resource may not see this
        module's files.
        """
        lines = ['mkdir -p "$settings/compilers"']
        for path in sorted(CMAKE_SETTINGS.rglob("*.cmake")):
            name = path.relative_to(CMAKE_SETTINGS).as_posix()
            text = path.read_text()
            # The heredoc's end must start a line
            text = text if text.endswith("\n") else text + "\n"
            lines.append(f"cat > \"$settings/{name}\" <<'{_HEREDOC}'\n{text}{_HEREDOC}")
        return "\n".join(lines) + "\n"

    @bash_task
    def _build_wps(self, wps_dir: str) -> str:
        """Build ungrib with WPS's CMake build, on ``compute``, and install it.

        It is built without WRF, with the zlib, libpng and JasPer that WPS
        holds, since its CMake build takes only JasPer 1.900. CMake finds the
        compilers, from ``FC`` and ``CC`` or on ``PATH``, and the settings in
        ``cmake/`` beside this module give the flags WPS needs for the Fortran
        compiler it found, in place of ``configure_new``'s stanzas.
        """
        version = self.wps_version
        source = f"{wps_dir}/src-{version}"
        prefix = f"{wps_dir}/{version}"
        start = textwrap.dedent(
            f"""\
            set -eu -o pipefail
            echo "Started build at $(date)"
            echo "Executing on $(hostname)"
            source={shlex.quote(source)}
            prefix={shlex.quote(prefix)}
            # Start from an empty prefix so a failed earlier install leaves nothing
            rm -rf "$prefix"
            cd "$source"
            rm -rf _build
            # The compiler settings, which CMake reads after WPS's project()
            settings="$source/chiltepin-cmake"
            """
        )
        build = textwrap.dedent(
            f"""\
            cmake -S . -B _build -DCMAKE_INSTALL_PREFIX="$prefix" \\
                -DCMAKE_PROJECT_INCLUDE="$settings/wps_compilers.cmake" \\
                -DUSE_WRF=OFF -DBUILD_EXTERNALS=ON
            cmake --build _build -j {self.build_jobs}
            cmake --install _build
            # The Vtables ungrib reads, beside it, and the settings it was built with
            mkdir -p "$prefix/share"
            cp -r ungrib/Variable_Tables "$prefix/share/"
            cp -r "$settings" "$prefix/share/chiltepin-cmake"
            if [ ! -x "$prefix/bin/ungrib.exe" ] && [ ! -x "$prefix/bin/ungrib" ]; then
                echo "The build installed no ungrib in $prefix/bin" >&2
                ls -l "$prefix/bin" >&2 || true
                exit 1
            fi
            # Mark the install complete, with what it was built from and with
            {{
                printf 'WPS %s\\nsha256 %s\\n' {shlex.quote(version)} \\
                    "$(cat "$source/../src-{version}.sha256")"
                cat _build/chiltepin-compilers.txt
            }} > "$prefix/.installed.tmp"
            mv "$prefix/.installed.tmp" "$prefix/.installed"
            # The source and build are no longer needed. A failed build keeps
            # them to debug.
            cd /
            rm -rf "$source" || true
            echo "Completed build at $(date)"
            """
        )
        return start + self._cmake_settings() + build

    @agent_action
    async def install_wps(self, wps_dir: str) -> str:
        """Download and build WPS's ungrib in a directory, unless it is built there.

        The WPS release is downloaded on the ``service`` resource and built on
        the ``compute`` resource, in ``wps_dir/<version>``, without WRF, with
        WPS's CMake build. Its Vtables are copied to
        ``wps_dir/<version>/share/Variable_Tables``. An experiment's own WPS
        directory, such as ``<experiment>/tools/wps``, keeps the experiment
        self-contained. Called by ``run_ungrib()`` when it needs WPS, but can
        be called earlier.

        Parameters
        ----------
        wps_dir : str
            The directory to build WPS in

        Returns
        -------
        str
            The path of the ungrib executable

        Raises
        ------
        ValueError
            If ``wps_dir`` is not a path.
        RuntimeError
            If the ``service`` or ``compute`` resource is not defined, or the
            download or build fails. The message names the log.
        """
        directory = self._path(wps_dir, "wps_dir")
        prefix = self._prefix(directory)
        lock = self._install_locks.setdefault(str(prefix), asyncio.Lock())
        async with lock:
            executable = self._executable(prefix)
            if executable is not None:
                return str(executable)
            self._require_resources("Installing WPS", "service", "compute")
            logs = directory / "logs"
            logs.mkdir(parents=True, exist_ok=True)
            download = self._download_wps(
                str(directory),
                executor=["service"],
                stdout=str(logs / "wps_download.stdout"),
                stderr=str(logs / "wps_download.stderr"),
            )
            build = self._build_wps(
                str(directory),
                executor=["compute"],
                stdout=str(logs / "wps_build.stdout"),
                stderr=str(logs / "wps_build.stderr"),
                inputs=[download],
            )
            # The build runs once the download ends, even if the wait is
            # cancelled, so a cancelled wait waits for it too
            for stage, future in (("download", download), ("build", build)):
                try:
                    await wait_for_task(future, also=[build])
                except BashExitFailure as e:
                    raise RuntimeError(
                        f"WPS {stage} failed (exit {e.exitcode}), see "
                        f"{logs}/wps_{stage}.stderr"
                    ) from e
                except Exception as e:
                    raise RuntimeError(f"WPS {stage} failed: {e}") from e
            executable = self._executable(prefix)
            if executable is None:
                raise RuntimeError(
                    f"The WPS build finished but {prefix} has no ungrib, see "
                    f"{logs}/wps_build.stderr"
                )
            return str(executable)

    # Running ungrib

    @python_task
    def _run_ungrib(
        self,
        config: dict[str, Any],
        run_dir: str,
        custom_vtable: str | None,
        record: dict[str, Any],
    ) -> dict[str, Any]:
        """Run ungrib on ``compute``, in a new directory beside ``run_dir``.

        The new directory takes ``run_dir``'s place once every intermediate
        file is there, so a run that fails leaves ``run_dir`` as it was.
        Returns the record written in it, as ``ungrib.json``, or
        ``{"error": ...}``, since the exception does not cross the executor as
        it is raised.
        """
        from uwtools.api.ungrib import Ungrib

        final = Path(run_dir)
        build = final.with_name(f".{final.name}.new-{uuid.uuid4().hex[:8]}")
        build.mkdir(parents=True)
        try:
            ungrib = dict(config["ungrib"], rundir=str(build))
            if custom_vtable is not None:
                # A copy, so the run keeps the Vtable it read
                copy = build / _ungrib.vtable_copy_name(Path(custom_vtable).name)
                shutil.copyfile(custom_vtable, copy)
                ungrib["vtable"] = str(copy)
            times = [
                dt.datetime.fromisoformat(output["valid_time"].rstrip("Z"))
                for output in record["outputs"]
            ]
            Ungrib(config={"ungrib": ungrib}).run()
            made = _ungrib.outputs(str(build), times)
            missing = [Path(path).name for path in made if not os.path.isfile(path)]
            empty = [
                Path(path).name
                for path in made
                if os.path.isfile(path) and os.path.getsize(path) == 0
            ]
            problem = None
            # uwtools writes the done file only if ungrib exits 0
            if not (build / "runscript.ungrib.done").is_file():
                problem = "ungrib failed"
            elif missing:
                problem = f"ungrib made no {', '.join(missing)}"
            elif empty:
                problem = (
                    f"ungrib made {', '.join(empty)} empty, as it does when its "
                    "Vtable matches none of the GRIB files' fields"
                )
            if problem is not None:
                log = _ungrib.tail(str(build / "ungrib.log")) or _ungrib.tail(
                    str(build / "runscript.ungrib.out")
                )
                return {"error": f"{problem}. The end of its log:\n{log}"}
            if custom_vtable is not None:
                # uwtools links the Vtable by its absolute path, which moves
                # with the directory, so the link is made relative
                link = build / "Vtable"
                link.unlink()
                link.symlink_to(Path(ungrib["vtable"]).name)
                record["vtable"]["copy"] = str(final / Path(ungrib["vtable"]).name)
            (build / RECORD).write_text(json.dumps(record, indent=2) + "\n")
            if final.exists():
                old = final.with_name(f".{final.name}.old-{uuid.uuid4().hex[:8]}")
                final.rename(old)
                try:
                    build.rename(final)
                except OSError:
                    # Put the earlier run back, so run_dir is as it was
                    old.rename(final)
                    raise
                shutil.rmtree(old, ignore_errors=True)
            else:
                build.rename(final)
            return record
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}
        finally:
            if build.exists():
                shutil.rmtree(build, ignore_errors=True)

    @staticmethod
    def _md5(path: str) -> str:
        """Return a file's MD5, as hex."""
        digest = hashlib.md5(usedforsecurity=False)
        with open(path, "rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @agent_action
    async def run_ungrib(
        self, request: dict[str, Any], overwrite: bool = False
    ) -> dict[str, Any]:
        """Run ungrib on a run's input data, unless it has already run on it.

        The GRIB files are those the input data agent staged for one run, as
        its ``input_data.json`` lists them. ungrib reads them, from the first
        valid time to the last, every interval, through uwtools' ungrib driver,
        on the ``compute`` resource, and writes an intermediate file for each
        time, ``FILE:YYYY-MM-DD_HH``. The Vtable is WPS's for the input data's
        source and grid, or the request's own. WPS is built first if it is not
        built in ``wps_dir``.

        ungrib runs in a new directory beside ``run_dir``, which takes its
        place once every intermediate file is there, so a run that fails
        leaves ``run_dir`` as it was. ``run_dir`` gets ``ungrib.json``, which
        records what the run read and made. A run of the same files, Vtable
        and WPS version is reused.

        Parameters
        ----------
        request : dict
            * ``input_data``: the path of the run's ``input_data.json``
            * ``run_dir``: the directory to run ungrib in, such as
              ``<experiment>/<cycle>/ungrib``
            * ``wps_dir``: the directory WPS is built in, as for
              ``install_wps()``
            * ``vtable``: optionally, the path of a Vtable of your own, which
              is copied into the run, in place of WPS's for the source
        overwrite : bool, optional
            Whether to run ungrib again, even if it has run on these files, by
            default False

        Returns
        -------
        dict
            The run's record, as ``ungrib.json`` holds it: the ``wps_version``,
            the ``vtable`` read, its ``name``, ``source`` path and ``md5``, the
            ``input_data`` manifest, the ``inputs``, each GRIB file's ``path``,
            ``size`` and ``md5``, the ``start``, ``stop`` and ``step_hours``,
            and the ``outputs``, each intermediate file's ``path`` and
            ``valid_time``. The result also has ``run_dir``, ``record``, the path of
            ``ungrib.json``, and ``reused``.

        Raises
        ------
        ValueError
            If the request is invalid, its input data is not all staged or not
            evenly spaced in time, its source has no WPS Vtable and it gives
            none, or a GRIB file or its Vtable is not there.
        FileExistsError
            If ``run_dir`` holds something that is not a run of ungrib.
        RuntimeError
            If the ``service`` or ``compute`` resource is not defined, WPS
            cannot be built, or ungrib fails.
        """
        if not isinstance(overwrite, bool):
            raise ValueError(f"overwrite must be True or False, got {overwrite!r}")
        if not isinstance(request, dict):
            raise ValueError(
                f"The request must be a dict, got {type(request).__name__}"
            )
        unknown = sorted(str(key) for key in request if key not in REQUEST_KEYS)
        if unknown:
            raise ValueError(
                f"Unknown request keys: {', '.join(unknown)}. Valid keys: "
                f"{', '.join(sorted(REQUEST_KEYS))}"
            )
        input_data = self._path(request.get("input_data"), "input_data")
        run_dir = self._path(request.get("run_dir"), "run_dir")
        wps_dir = self._path(request.get("wps_dir"), "wps_dir")
        custom = request.get("vtable")
        custom_vtable = None if custom is None else self._path(custom, "vtable")
        manifest = _ungrib.read_input(str(input_data))
        step_hours = _ungrib.interval_hours(manifest["times"])
        missing = [path for path in manifest["paths"] if not os.path.isfile(path)]
        if missing:
            raise ValueError(
                f"{len(missing)} of the GRIB files {input_data} lists are not there, "
                f"such as {missing[0]}. Stage them again with fetch_input_data"
            )
        name = _ungrib.vtable_name(manifest["source"], manifest["grid"])
        if custom_vtable is None and name is None:
            raise ValueError(
                f"WPS has no Vtable known for {manifest['source']} {manifest['grid']}. "
                "Give the path of one as vtable"
            )
        if custom_vtable is not None and not custom_vtable.is_file():
            raise ValueError(f"There is no Vtable at {custom_vtable}")
        record_path = run_dir / RECORD
        if run_dir.exists() and not record_path.is_file():
            if not run_dir.is_dir() or any(run_dir.iterdir()):
                raise FileExistsError(
                    f"{run_dir} holds something that is not a run of ungrib, so it is "
                    "not replaced. Choose another run_dir, or empty it"
                )
        self._require_resources("Running ungrib", "compute")
        executable = await self.install_wps(str(wps_dir))
        prefix = self._prefix(wps_dir)
        vtable = (
            custom_vtable
            if custom_vtable is not None
            else prefix / "share" / "Variable_Tables" / name
        )
        if not vtable.is_file():
            raise ValueError(f"WPS {self.wps_version} has no {name} in {vtable.parent}")
        inputs = [
            {"path": entry["path"], "size": entry.get("size"), "md5": entry.get("md5")}
            for entry in manifest["files"]
        ]
        record = {
            "wps_version": self.wps_version,
            "vtable": {
                "name": vtable.name,
                "source": str(vtable),
                "md5": self._md5(str(vtable)),
            },
            "input_data": str(input_data),
            "inputs": inputs,
            "start": manifest["times"][0].strftime("%Y-%m-%dT%H:%M:%SZ"),
            "stop": manifest["times"][-1].strftime("%Y-%m-%dT%H:%M:%SZ"),
            "step_hours": step_hours,
            "outputs": [
                {"path": path, "valid_time": time.strftime("%Y-%m-%dT%H:%M:%SZ")}
                for path, time in zip(
                    _ungrib.outputs(str(run_dir), manifest["times"]), manifest["times"]
                )
            ],
        }
        if not overwrite:
            kept = self._reusable(record_path, record)
            if kept is not None:
                return {
                    **kept,
                    "run_dir": str(run_dir),
                    "record": str(record_path),
                    "reused": True,
                }
        config = _ungrib.config_of(manifest, str(run_dir), str(vtable), executable)
        future = self._run_ungrib(
            config,
            str(run_dir),
            None if custom_vtable is None else str(custom_vtable),
            record,
            executor=["compute"],
        )
        try:
            made = await wait_for_task(future)
        except Exception as e:
            raise RuntimeError(f"Running ungrib failed: {e}") from e
        if "error" in made:
            raise RuntimeError(f"Running ungrib failed: {made['error']}")
        return {
            **made,
            "run_dir": str(run_dir),
            "record": str(record_path),
            "reused": False,
        }

    @staticmethod
    def _reusable(path: Path, wanted: dict[str, Any]) -> dict[str, Any] | None:
        """Return a run's record if it read what ``wanted`` would, and made it all."""
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            return None
        same = ("wps_version", "vtable", "inputs", "start", "stop", "step_hours")
        if not isinstance(record, dict):
            return None
        theirs = dict(record.get("vtable") or {})
        theirs.pop("copy", None)
        if theirs != wanted["vtable"]:
            return None
        if any(record.get(key) != wanted[key] for key in same if key != "vtable"):
            return None
        outputs = record.get("outputs")
        if (
            not isinstance(outputs, list)
            or not all(isinstance(o, dict) for o in outputs)
            or [o.get("path") for o in outputs]
            != [o["path"] for o in wanted["outputs"]]
        ):
            return None
        if not all(os.path.isfile(o["path"]) for o in outputs):
            return None
        return record


@chiltepin_agent()
class WPSAgent(_WPSBehavior):
    """Deployable agent that builds WPS's ungrib and runs it on a run's input data.

    Parameters
    ----------
    wps_version : str, optional
        The WPS release to build, by default ``"4.7.0"``
    build_jobs : int, optional
        How many compiles the build runs at once, by default 1
    """
