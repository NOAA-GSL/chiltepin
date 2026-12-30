# SPDX-License-Identifier: Apache-2.0
"""Build UPP, and write GRIB2 files from MPASSIT's files with it."""

import asyncio
import datetime as dt
import json
import logging
import os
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
from chiltepin.agents.upp import _control, _mpas
from chiltepin.tasks import bash_task, python_task

logger = logging.getLogger(__name__)

# The UPP built: NOAA-EMC's develop at 394e2f9, with one fix, until NOAA-EMC
# has it: its MPAS reader copied the staggered U to im+1, past the end of the
# array it copies to, which corrupted the heap when UPP ran on more than one rank.
# Its reader of MPASSIT's files takes PHB as the height, in m, which the MPASSIT
# the MPASSIT agent builds writes, so the two pins move together.
REPOSITORY = "christopherwharrop-noaa/UPP"
COMMIT = "c2dfdbf00325c8602024f1f3653296170bf05f1f"
# The keys of a request to run UPP
REQUEST_KEYS = frozenset(("mpassit", "upp_dir", "run_dir", "ranks"))
RECORD = "upp.json"
# The longest a log's end is, in an error
_TAIL = 2000


def _tail(path: Path) -> str:
    """Return the end of a log, or a note that there is none.

    Parameters
    ----------
    path : Path
        The log

    Returns
    -------
    str
        Its last ``_TAIL`` characters
    """
    try:
        return path.read_text(errors="replace")[-_TAIL:]
    except OSError:
        return f"({path} was not written)"


class _UPPBehavior:
    """UPP behavior: building UPP, and running it on MPASSIT's files.

    ``install_upp()`` builds UPP with its CMake build, in a directory of an
    experiment's own, and makes its control files. ``run_upp()`` runs it,
    through uwtools' UPP driver, on each time MPASSIT interpolated, and writes
    the fields of the control file for the forecast's microphysics to GRIB2.
    """

    def __init__(self, build_jobs: int = 4, ranks_per_node: int | None = None):
        """Initialize the UPP behavior.

        Parameters
        ----------
        build_jobs : int, optional
            How many compiles the build runs at once, by default 4
        ranks_per_node : int, optional
            How many MPI ranks of a run go on each node of the ``mpi``
            resource, by default all of them on one node

        Raises
        ------
        ValueError
            If ``build_jobs`` is not a whole number from 1 to 64, or
            ``ranks_per_node`` is not a positive integer.
        """
        if (
            isinstance(build_jobs, bool)
            or not isinstance(build_jobs, int)
            or not 1 <= build_jobs <= 64
        ):
            raise ValueError(
                f"build_jobs must be a whole number from 1 to 64, got {build_jobs!r}"
            )
        if ranks_per_node is not None and (
            isinstance(ranks_per_node, bool)
            or not isinstance(ranks_per_node, int)
            or ranks_per_node < 1
        ):
            raise ValueError(
                f"ranks_per_node must be a positive integer, got {ranks_per_node!r}"
            )
        self.build_jobs = build_jobs
        self.ranks_per_node = ranks_per_node
        # Serializes the builds of each UPP directory, and the runs in each run
        # directory
        self._locks: dict[str, asyncio.Lock] = {}

    def __getstate__(self) -> dict[str, Any]:
        """Return picklable state for task submission.

        Task methods send ``self`` to workers. A lock with waiting requests cannot
        be pickled, and workers do not need the locks.
        """
        state = self.__dict__.copy()
        del state["_locks"]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore state on a worker, with no locks.

        Parameters
        ----------
        state : dict
            The state ``__getstate__()`` returned
        """
        self.__dict__.update(state)
        self._locks = {}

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

        Parameters
        ----------
        action : str
            What needs them, for the message
        *needed : str
            The resources' names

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

    def _geometry(self, ranks: int) -> dict[str, int]:
        """Return the task geometry of a run on ``ranks`` ranks of ``mpi``.

        The ranks go on as few nodes as ``ranks_per_node`` allows, or on one.

        Parameters
        ----------
        ranks : int
            The run's ranks

        Returns
        -------
        dict
            Its ``num_nodes``, ``num_ranks`` and ``ranks_per_node``
        """
        per_node = min(self.ranks_per_node or ranks, ranks)
        return {
            "num_nodes": -(-ranks // per_node),
            "num_ranks": ranks,
            "ranks_per_node": per_node,
        }

    # Paths

    @staticmethod
    def _path(value: Any, key: str) -> Path:
        """Return a path a request gives, made absolute on the agent.

        Parameters
        ----------
        value : Any
            What the request gives
        key : str
            Its key, for the message

        Returns
        -------
        Path
            The path

        Raises
        ------
        ValueError
            If it is not a non-empty string.
        """
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty path, got {value!r}")
        return Path(os.path.abspath(os.path.expanduser(value)))

    @staticmethod
    def _prefix(upp_dir: Path) -> Path:
        """Return the directory the agent's UPP is installed in.

        Parameters
        ----------
        upp_dir : Path
            The directory UPP is built in

        Returns
        -------
        Path
            ``<upp_dir>/<the commit's first 7 characters>``
        """
        return upp_dir / COMMIT[:7]

    @staticmethod
    def _executable(prefix: Path) -> Path | None:
        """Return the UPP a finished install has, or None if it has none.

        Parameters
        ----------
        prefix : Path
            The install's directory

        Returns
        -------
        Path or None
            Its ``bin/upp.x``, if the install is marked finished and has the
            control file of each suite, made with the fields the agent leaves
            out. An install whose control files leave out others, as one an
            earlier version of the agent made, is not one.
        """
        path = prefix / "bin" / "upp.x"
        try:
            marker = (prefix / ".installed").read_text().splitlines()
        except OSError:
            return None
        made = {f"left_out {suite} {_mpas.digest(suite)}" for suite in _mpas.SUITES}
        if (
            path.is_file()
            and os.access(path, os.X_OK)
            and made <= set(marker)
            and all(
                (prefix / "share" / "control" / f"{suite}.txt").is_file()
                for suite in _mpas.SUITES
            )
        ):
            return path
        return None

    # Installing

    @bash_task
    def _download_upp(self, upp_dir: str) -> str:
        """Download UPP's source, on ``service``, and record its checksum.

        Parameters
        ----------
        upp_dir : str
            The directory UPP is built in

        Returns
        -------
        str
            The script
        """
        source = f"{upp_dir}/src-{COMMIT[:7]}"
        url = f"https://github.com/{REPOSITORY}/archive/{COMMIT}.tar.gz"
        return textwrap.dedent(
            f"""\
            set -eu -o pipefail
            echo "Started download at $(date)"
            echo "Executing on $(hostname)"
            source={shlex.quote(source)}
            rm -rf "$source"
            mkdir -p "$source"
            cd "$source"
            wget -T 30 -t 3 -O upp.tar.gz {shlex.quote(url)}
            sha256sum upp.tar.gz | cut -d' ' -f1 > ../src-{COMMIT[:7]}.sha256
            tar --strip-components=1 -xzf upp.tar.gz
            rm upp.tar.gz
            echo "Completed download at $(date)"
            """
        )

    @bash_task
    def _build_upp(self, upp_dir: str) -> str:
        """Build UPP with its CMake build, on ``compute``, and install it.

        CMake finds the compilers, MPI and UPP's libraries, which the
        resource's environment provides, such as with ``module load``. UPP reads
        MPASSIT's files through the WRF I/O library, so it is built with it. Its
        ``parm`` and ``fix`` files are copied to the install's ``share``, for the
        control files and the runs.

        Parameters
        ----------
        upp_dir : str
            The directory UPP is built in

        Returns
        -------
        str
            The script
        """
        short = COMMIT[:7]
        source = f"{upp_dir}/src-{short}"
        checksum = f"{upp_dir}/src-{short}.sha256"
        prefix = f"{upp_dir}/{short}"
        return textwrap.dedent(
            f"""\
            set -eu -o pipefail
            echo "Started build at $(date)"
            echo "Executing on $(hostname)"
            source={shlex.quote(source)}
            checksum={shlex.quote(checksum)}
            prefix={shlex.quote(prefix)}
            # Start from an empty prefix so a failed earlier install leaves nothing
            rm -rf "$prefix"
            cd "$source"
            rm -rf _build
            cmake -S . -B _build -DCMAKE_INSTALL_PREFIX="$prefix" -DBUILD_WITH_WRFIO=ON
            cmake --build _build -j {self.build_jobs}
            cmake --install _build
            if [ ! -x "$prefix/bin/upp.x" ]; then
                echo "The build installed no upp.x in $prefix/bin" >&2
                ls -l "$prefix/bin" >&2 || true
                exit 1
            fi
            mkdir -p "$prefix/share/fix"
            cp -r parm "$prefix/share/parm"
            cp fix/*.dat "$prefix/share/fix/"
            cp "$checksum" "$prefix/share/source.sha256"
            echo "Completed build at $(date)"
            """
        )

    @python_task
    def _make_controls(self, upp_dir: str) -> dict[str, Any]:
        """Make the install's control files, on ``compute``, and mark it finished.

        Parameters
        ----------
        upp_dir : str
            The directory UPP is built in

        Returns
        -------
        dict
            ``{}``, or ``{"error": ...}``, since the exception does not cross
            the executor as it is raised
        """
        try:
            prefix = self._prefix(Path(upp_dir))
            share = prefix / "share"
            made = _mpas.make_controls(share)
            lines = [
                f"UPP {REPOSITORY} {COMMIT}",
                f"sha256 {(share / 'source.sha256').read_text().strip()}",
                *(f"control {suite} {md5}" for suite, md5 in made.items()),
                *(f"left_out {suite} {_mpas.digest(suite)}" for suite in made),
            ]
            (prefix / ".installed.tmp").write_text("\n".join(lines) + "\n")
            os.replace(prefix / ".installed.tmp", prefix / ".installed")
            # The source and build are no longer needed. A failed install keeps
            # them to debug.
            short = COMMIT[:7]
            shutil.rmtree(Path(upp_dir) / f"src-{short}", ignore_errors=True)
            (Path(upp_dir) / f"src-{short}.sha256").unlink(missing_ok=True)
            return {}
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}

    @agent_action
    async def install_upp(self, upp_dir: str) -> str:
        """Download and build UPP in a directory, unless it is built there.

        UPP's source, at the commit the agent pins, is downloaded on the
        ``service`` resource and built on the ``compute`` resource, with its
        CMake build, in ``upp_dir/<commit>``, where ``<commit>`` is the
        commit's first 7 characters. The control files are made there too, on
        the ``compute`` resource, from UPP's own, with UPP's preprocessor, which
        needs ``perl`` with ``XML::LibXML``: one for each microphysics the
        agent checks, WSM6 and Thompson. The build needs MPI, NetCDF and the
        libraries UPP lists in its ``modulefiles/upp_common.lua``, such as
        ``g2``, ``g2tmpl``, ``bacio``, ``w3emc``, ``nemsio``, ``sigio``,
        ``wrf-io`` and ``crtm``, from the resource's environment. An
        experiment's own UPP directory, such as ``<experiment>/tools/upp``,
        keeps the experiment self-contained. Called by ``run_upp()`` when it
        needs UPP, but can be called earlier.

        Parameters
        ----------
        upp_dir : str
            The directory to build UPP in

        Returns
        -------
        str
            The path of the UPP executable

        Raises
        ------
        ValueError
            If ``upp_dir`` is not a path.
        RuntimeError
            If the ``service`` or ``compute`` resource is not defined, or the
            download, build or the making of the control files fails. The
            message names the log.
        """
        directory = self._path(upp_dir, "upp_dir")
        prefix = self._prefix(directory)
        lock = self._locks.setdefault(f"install:{prefix}", asyncio.Lock())
        async with lock:
            executable = self._executable(prefix)
            if executable is not None:
                return str(executable)
            self._require_resources("Installing UPP", "service", "compute")
            logs = directory / "logs"
            logs.mkdir(parents=True, exist_ok=True)
            download = self._download_upp(
                str(directory),
                executor=["service"],
                stdout=str(logs / "upp_download.stdout"),
                stderr=str(logs / "upp_download.stderr"),
            )
            build = self._build_upp(
                str(directory),
                executor=["compute"],
                stdout=str(logs / "upp_build.stdout"),
                stderr=str(logs / "upp_build.stderr"),
                inputs=[download],
            )
            controls = self._make_controls(
                str(directory), executor=["compute"], inputs=[build]
            )
            # Each runs once the one before it ends, even if the wait is
            # cancelled, so a cancelled wait waits for them too
            for stage, future in (
                ("download", download),
                ("build", build),
                ("controls", controls),
            ):
                try:
                    answer = await wait_for_task(future, also=[build, controls])
                except BashExitFailure as e:
                    raise RuntimeError(
                        f"UPP {stage} failed (exit {e.exitcode}), see "
                        f"{logs}/upp_{stage}.stderr"
                    ) from e
                except Exception as e:
                    raise RuntimeError(f"UPP {stage} failed: {e}") from e
                if stage == "controls" and "error" in answer:
                    raise RuntimeError(
                        f"Making UPP's control files failed: {answer['error']}"
                    )
            executable = self._executable(prefix)
            if executable is None:
                raise RuntimeError(
                    f"The UPP build finished but {prefix} has no upp.x or control "
                    f"files, see {logs}/upp_build.stderr"
                )
            return str(executable)

    # Running UPP

    @python_task
    def _run_time(
        self,
        config: dict[str, Any],
        start: str,
        valid: str,
    ) -> dict[str, Any]:
        """Run UPP on one time of MPASSIT's files, on ``mpi``.

        Parameters
        ----------
        config : dict
            uwtools' UPP configuration, as ``_mpas.config_of()`` makes it, whose
            run directory is made here
        start : str
            The forecast's start, as its record has it
        valid : str
            The time, as ``YYYY-MM-DDTHH:MM:SSZ``

        Returns
        -------
        dict
            ``{"files": ..., "messages": ..., "not_found": ...}``, the GRIB2
            files UPP wrote by name, the count of messages of each, and the
            inputs it did not find, or ``{"error": ...}``, since the exception
            does not cross the executor as it is raised
        """
        from uwtools.api.upp import UPP

        try:
            rundir = Path(config["upp"]["rundir"])
            rundir.mkdir(parents=True)
            cycle = dt.datetime.fromisoformat(start.rstrip("Z"))
            leadtime = dt.datetime.strptime(valid, "%Y-%m-%dT%H:%M:%SZ") - cycle
            driver = UPP(cycle=cycle, leadtime=leadtime, config=config)
            ready = driver.run().ready
            log = rundir / "runscript.upp.out"
            paths = [Path(path) for path in driver.output["paths"]]
            # uwtools writes the done file only if UPP exits 0
            if not ready or not all(
                path.is_file() and path.stat().st_size > 0 for path in paths
            ):
                return {
                    "error": f"UPP failed at {valid}. The end of its log:\n{_tail(log)}"
                }
            for path in paths:
                _control.statistics(path)
            return {
                "files": {path.name.split(".")[0]: str(path) for path in paths},
                "messages": {
                    path.name.split(".")[0]: _control.messages(path) for path in paths
                },
                "not_found": _control.not_found(log.read_text(errors="replace")),
            }
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}

    @staticmethod
    def _read_mpassit(mpassit_dir: Path) -> dict[str, Any]:
        """Return the record of a run of MPASSIT and of the forecast it read.

        Parameters
        ----------
        mpassit_dir : Path
            The ``run_dir`` of MPASSIT

        Returns
        -------
        dict
            The ``suite`` of the forecast's microphysics, its ``start``, and the
            ``outputs``, each with its ``path`` and ``time``

        Raises
        ------
        ValueError
            If it has no run of MPASSIT, its files are not there, the forecast
            has changed since, or the forecast's microphysics is not one the
            agent has a control file for.
        """
        try:
            record = json.loads((mpassit_dir / "mpassit.json").read_text())
            forecast_dir = Path(record["forecast"])
            forecast_md5 = str(record["forecast_md5"])
            outputs = [
                {"path": str(entry["path"]), "time": str(entry["time"])}
                for entry in record["outputs"]
            ]
            forecast = json.loads((forecast_dir / "forecast.json").read_text())
            start = str(forecast["start"])
            namelist = dict(forecast["namelist"])
        except (OSError, ValueError, KeyError, TypeError):
            raise ValueError(
                f"{mpassit_dir} has no run of MPASSIT. Run MPASSIT first"
            ) from None
        if _control.md5(forecast_dir / "forecast.json") != forecast_md5:
            raise ValueError(
                f"The files in {mpassit_dir} were made from another run of the "
                f"forecast in {forecast_dir}. Run MPASSIT again"
            )
        missing = [
            entry["path"] for entry in outputs if not os.path.isfile(entry["path"])
        ]
        if missing or not outputs:
            raise ValueError(
                f"MPASSIT's run in {mpassit_dir} is missing "
                f"{len(missing) or 'all'} of its files, such as "
                f"{missing[0] if missing else mpassit_dir}. Run it again"
            )
        # UPP names its files for the whole forecast hour, and the times' files
        # go side by side, so two times of one hour would be one file
        hours: dict[int, str] = {}
        cycle = dt.datetime.fromisoformat(start.rstrip("Z"))
        for entry in outputs:
            lead = dt.datetime.strptime(entry["time"], "%Y-%m-%dT%H:%M:%SZ") - cycle
            hour = int(lead.total_seconds() // 3600)
            if hour in hours:
                raise ValueError(
                    f"MPASSIT's run in {mpassit_dir} has two times of forecast hour "
                    f"{hour}, {hours[hour]} and {entry['time']}, whose files UPP "
                    "would name alike"
                )
            hours[hour] = entry["time"]
        return {
            "suite": _mpas.suite_of(namelist),
            "start": start,
            "outputs": outputs,
        }

    @staticmethod
    def _reusable(path: Path, wanted: dict[str, Any]) -> dict[str, Any] | None:
        """Return a run's record if it made what ``wanted`` would, and made it all.

        Parameters
        ----------
        path : Path
            The run's record
        wanted : dict
            The record a run of the request would write, before it runs

        Returns
        -------
        dict or None
            The run's record, or None if it is not one to reuse
        """
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            return None
        if not isinstance(record, dict) or any(
            record.get(key) != value for key, value in wanted.items()
        ):
            return None
        outputs = record.get("outputs")
        if not isinstance(outputs, list) or not all(
            isinstance(entry, dict)
            and isinstance(entry.get("files"), dict)
            and all(os.path.isfile(str(name)) for name in entry["files"].values())
            for entry in outputs
        ):
            return None
        return record

    @agent_action
    async def run_upp(
        self, request: dict[str, Any], overwrite: bool = False
    ) -> dict[str, Any]:
        """Write GRIB2 files from MPASSIT's files, unless they are written.

        UPP reads each file MPASSIT interpolated, through uwtools' UPP driver,
        on the ``mpi`` resource, and writes the fields of its control file as
        ``POSTPRS``, ``POSTNAT`` and ``POSTTWO`` GRIB2 files, named for the
        forecast hour, such as ``POSTTWO.GrbF06``, in ``run_dir``. The times run
        at once, each in a directory of its own. UPP is built first if it is not
        built in ``upp_dir``.

        UPP reads an input its file lacks as zero, and assumes the Thompson
        microphysics for every MPAS forecast. So the control file is UPP's for
        RRFS's MPAS forecasts without the fields that depend on an input MPAS
        does not supply, and, for a forecast with the WSM6 microphysics, those
        that depend on the Thompson scheme or the MYNN boundary layer. Each field
        written has the inputs it needs. The record names the inputs UPP did not
        find, which no written field uses. A forecast with another microphysics
        is refused.

        UPP runs in a new directory beside ``run_dir``, which takes its place
        once every time is done, so a run that fails leaves ``run_dir`` as it
        was. ``run_dir`` gets ``upp.json``, which records what the run read and
        made. A run of the same MPASSIT files, microphysics and UPP is reused.

        Parameters
        ----------
        request : dict
            * ``mpassit``: the ``run_dir`` of MPASSIT
            * ``upp_dir``: the directory UPP is built in, as for
              ``install_upp()``
            * ``run_dir``: the directory to run UPP in, such as
              ``<experiment>/<cycle>/upp``
            * ``ranks``: the MPI ranks to run each time with, by default 1
        overwrite : bool, optional
            Whether to run UPP again, even if it has run on the files, by
            default False

        Returns
        -------
        dict
            The run's record, as ``upp.json`` holds it: the ``upp`` built, its
            ``repository`` and ``commit``, the ``mpassit`` run and the MD5 of its
            record, ``mpassit_md5``, the ``suite``, the digest of the fields it
            leaves out, ``left_out``, the MD5 of its control file,
            ``control_md5``, and the ``outputs``, each time's ``time``,
            its ``files`` by name, their ``messages`` and the inputs UPP did not
            find, ``not_found``. The result also has ``run_dir``, ``record``, the
            path of ``upp.json``, and ``reused``.

        Raises
        ------
        ValueError
            If the request is invalid, MPASSIT's files are not there or have two
            times of one forecast hour, or the forecast's microphysics is not
            WSM6 or Thompson.
        FileExistsError
            If ``run_dir`` holds something that is not a run of UPP.
        RuntimeError
            If a resource is not defined, UPP cannot be built, or UPP fails.
            The message has the end of its log.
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
        mpassit_dir = self._path(request.get("mpassit"), "mpassit")
        upp_dir = self._path(request.get("upp_dir"), "upp_dir")
        run_dir = self._path(request.get("run_dir"), "run_dir")
        ranks = request.get("ranks", 1)
        if isinstance(ranks, bool) or not isinstance(ranks, int) or ranks < 1:
            raise ValueError(f"ranks must be a positive integer, got {ranks!r}")
        mpassit = self._read_mpassit(mpassit_dir)
        suite = mpassit["suite"]
        record_path = run_dir / RECORD
        control = self._prefix(upp_dir) / "share" / "control" / f"{suite}.txt"
        wanted = {
            "step": "upp",
            "upp": {"repository": REPOSITORY, "commit": COMMIT},
            "mpassit": str(mpassit_dir),
            "mpassit_md5": _control.md5(mpassit_dir / "mpassit.json"),
            "suite": suite,
            "left_out": _mpas.digest(suite),
            # The control file the run used, if UPP is built, so a run made with
            # another is not reused
            "control_md5": _control.md5(control) if control.is_file() else None,
        }
        lock = self._locks.setdefault(f"run:{run_dir}", asyncio.Lock())
        async with lock:
            if run_dir.exists() and not record_path.is_file():
                if not run_dir.is_dir() or any(run_dir.iterdir()):
                    raise FileExistsError(
                        f"{run_dir} holds something that is not a run of UPP, so "
                        "it is not replaced. Choose another run_dir, or empty it"
                    )
            result = {"run_dir": str(run_dir), "record": str(record_path)}
            if not overwrite:
                kept = self._reusable(record_path, wanted)
                if kept is not None:
                    return {**kept, **result, "reused": True}
            self._require_resources("Running UPP", "service", "compute", "mpi")
            executable = await self.install_upp(str(upp_dir))
            share = self._prefix(upp_dir) / "share"
            wanted["control_md5"] = _control.md5(control)
            build = run_dir.with_name(f".{run_dir.name}.new-{uuid.uuid4().hex[:8]}")
            build.mkdir(parents=True)
            try:
                futures = []
                names = []
                for entry in mpassit["outputs"]:
                    name = os.path.basename(entry["path"])
                    names.append(_mpas.stamp(entry["path"]))
                    links = {
                        _control.TABLE: str(share / "parm" / _control.TABLE),
                        **{
                            lookup: str(share / "fix" / lookup)
                            for lookup in _control.LOOKUPS
                        },
                        name: entry["path"],
                    }
                    config = _mpas.config_of(
                        str(control),
                        executable,
                        str(build / names[-1]),
                        links,
                        name,
                        entry["time"],
                    )
                    futures.append(
                        self._run_time(
                            config,
                            mpassit["start"],
                            entry["time"],
                            executor=["mpi"],
                            chiltepin_task_geometry=self._geometry(ranks),
                        )
                    )
                # In turn, since they all run already, with those after each in
                # its also, so a cancelled wait waits for every one still running
                made = []
                for index, future in enumerate(futures):
                    try:
                        made.append(
                            await wait_for_task(future, also=futures[index + 1 :])
                        )
                    except Exception as e:
                        made.append({"error": f"{type(e).__name__}: {e}"})
                errors = [entry["error"] for entry in made if "error" in entry]
                if errors:
                    raise RuntimeError(f"Running UPP failed: {errors[0]}")
                outputs = []
                for entry, stamp, answer in zip(mpassit["outputs"], names, made):
                    files = {}
                    for key, path in answer["files"].items():
                        # The file's name is the forecast hour's, so the times'
                        # files go side by side
                        final = Path(path).name
                        os.replace(path, build / final)
                        stats = Path(path + ".stats")
                        if stats.is_file():
                            os.replace(stats, build / (final + ".stats"))
                        files[key] = str(run_dir / final)
                    outputs.append(
                        {
                            "time": entry["time"],
                            "files": files,
                            "messages": answer["messages"],
                            "not_found": answer["not_found"],
                        }
                    )
                record = {**wanted, "outputs": outputs}
                (build / RECORD).write_text(json.dumps(record, indent=2) + "\n")
                if run_dir.exists():
                    old = run_dir.with_name(
                        f".{run_dir.name}.old-{uuid.uuid4().hex[:8]}"
                    )
                    run_dir.rename(old)
                    try:
                        build.rename(run_dir)
                    except OSError:
                        # Put the earlier run back, so run_dir is as it was
                        old.rename(run_dir)
                        raise
                    shutil.rmtree(old, ignore_errors=True)
                else:
                    build.rename(run_dir)
            finally:
                if build.exists():
                    shutil.rmtree(build, ignore_errors=True)
            return {**record, **result, "reused": False}


@chiltepin_agent()
class UPPAgent(_UPPBehavior):
    """Deployable agent that builds UPP and writes GRIB2 files from MPASSIT's with it.

    Parameters
    ----------
    build_jobs : int, optional
        How many compiles the build runs at once, by default 4
    ranks_per_node : int, optional
        How many MPI ranks of a run go on each node of the ``mpi`` resource, by
        default all of them on one node
    """
