# SPDX-License-Identifier: Apache-2.0
"""Build MPASSIT, and interpolate an MPAS forecast's files to a regular grid with it."""

import asyncio
import datetime as dt
import hashlib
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
from chiltepin.agents.mpas import _mpassit
from chiltepin.tasks import bash_task, python_task

logger = logging.getLogger(__name__)

# The MPASSIT built: NOAA-GSL's gsl/develop at 58fc18d, with two fixes, until
# NOAA-GSL has them: the fill of the staggered V's unmapped points, and the units
# of the nVertLevelsP1 fields, which were left unset, so the ranks wrote W with
# different units and hung in nf90_enddef. The pin also
# has to stay on this MPASSIT until UPP has the change that matches the
# gsl/develop that followed it, which writes PHB as a geopotential, in m2 s-2,
# not as the height, in m, that this MPASSIT writes and UPP reads.
REPOSITORY = "christopherwharrop-noaa/MPASSIT"
COMMIT = "480add9ffc0314012fd7218f09e3e2d29304ac64"
# The keys of a request to run MPASSIT
REQUEST_KEYS = frozenset(("forecast", "mpassit_dir", "run_dir", "ranks", "target_grid"))
RECORD = "mpassit.json"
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


class _MPASSITBehavior:
    """MPASSIT behavior: building MPASSIT, and running it on a forecast.

    ``install_mpassit()`` builds MPASSIT with its CMake build, in a directory
    of an experiment's own. ``run_mpassit()`` runs it, through uwtools'
    MPASSIT driver, on each time a forecast wrote a history and a diagnostics
    file, and interpolates them to a regular grid, in WRF's form, which UPP
    reads.
    """

    def __init__(self, build_jobs: int = 4, ranks_per_node: int | None = None):
        """Initialize the MPASSIT behavior.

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
        # Serializes the builds of each MPASSIT directory, and the runs in each
        # run directory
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
    def _prefix(mpassit_dir: Path) -> Path:
        """Return the directory the agent's MPASSIT is installed in.

        Parameters
        ----------
        mpassit_dir : Path
            The directory MPASSIT is built in

        Returns
        -------
        Path
            ``<mpassit_dir>/<the commit's first 7 characters>``
        """
        return mpassit_dir / COMMIT[:7]

    @staticmethod
    def _executable(prefix: Path) -> Path | None:
        """Return the MPASSIT a finished install has, or None if it has none.

        Parameters
        ----------
        prefix : Path
            The install's directory

        Returns
        -------
        Path or None
            Its ``bin/mpassit``
        """
        path = prefix / "bin" / "mpassit"
        if (
            (prefix / ".installed").is_file()
            and path.is_file()
            and os.access(path, os.X_OK)
        ):
            return path
        return None

    # Installing

    @bash_task
    def _download_mpassit(self, mpassit_dir: str) -> str:
        """Download MPASSIT's source, on ``service``, and record its checksum.

        Parameters
        ----------
        mpassit_dir : str
            The directory MPASSIT is built in

        Returns
        -------
        str
            The script
        """
        source = f"{mpassit_dir}/src-{COMMIT[:7]}"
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
            wget -T 30 -t 3 -O mpassit.tar.gz {shlex.quote(url)}
            sha256sum mpassit.tar.gz | cut -d' ' -f1 > ../src-{COMMIT[:7]}.sha256
            tar --strip-components=1 -xzf mpassit.tar.gz
            rm mpassit.tar.gz
            echo "Completed download at $(date)"
            """
        )

    @bash_task
    def _build_mpassit(self, mpassit_dir: str) -> str:
        """Build MPASSIT with its CMake build, on ``compute``, and install it.

        CMake finds the compilers, MPI, NetCDF and ESMF, which the resource's
        environment provides, such as with ``module load esmf``. Its variable
        lists, ``parm``, are copied to the install's ``share/parm``.

        Parameters
        ----------
        mpassit_dir : str
            The directory MPASSIT is built in

        Returns
        -------
        str
            The script
        """
        short = COMMIT[:7]
        source = f"{mpassit_dir}/src-{short}"
        checksum = f"{mpassit_dir}/src-{short}.sha256"
        prefix = f"{mpassit_dir}/{short}"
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
            cmake -S . -B _build -DCMAKE_INSTALL_PREFIX="$prefix"
            cmake --build _build -j {self.build_jobs}
            cmake --install _build
            mkdir -p "$prefix/share"
            cp -r parm "$prefix/share/parm"
            if [ ! -x "$prefix/bin/mpassit" ]; then
                echo "The build installed no mpassit in $prefix/bin" >&2
                ls -l "$prefix/bin" >&2 || true
                exit 1
            fi
            # Mark the install complete, with what it was built from
            printf 'MPASSIT %s %s\\nsha256 %s\\n' {shlex.quote(REPOSITORY)} \\
                {shlex.quote(COMMIT)} "$(cat "$checksum")" \\
                > "$prefix/.installed.tmp"
            mv "$prefix/.installed.tmp" "$prefix/.installed"
            # The source and build are no longer needed. A failed build keeps
            # them to debug.
            cd /
            rm -rf "$source" "$checksum" || true
            echo "Completed build at $(date)"
            """
        )

    @agent_action
    async def install_mpassit(self, mpassit_dir: str) -> str:
        """Download and build MPASSIT in a directory, unless it is built there.

        MPASSIT's source, at the commit the agent pins, is downloaded on the
        ``service`` resource and built on the ``compute`` resource, with its
        CMake build, in ``mpassit_dir/<commit>``, where ``<commit>`` is the
        commit's first 7 characters. The build needs MPI, NetCDF for C and
        Fortran, and ESMF 8.3 or newer, from the resource's environment. An
        experiment's own MPASSIT directory, such as
        ``<experiment>/tools/mpassit``, keeps the experiment self-contained.
        Called by ``run_mpassit()`` when it needs MPASSIT, but can be called
        earlier.

        Parameters
        ----------
        mpassit_dir : str
            The directory to build MPASSIT in

        Returns
        -------
        str
            The path of the MPASSIT executable

        Raises
        ------
        ValueError
            If ``mpassit_dir`` is not a path.
        RuntimeError
            If the ``service`` or ``compute`` resource is not defined, or the
            download or build fails. The message names the log.
        """
        directory = self._path(mpassit_dir, "mpassit_dir")
        prefix = self._prefix(directory)
        lock = self._locks.setdefault(f"install:{prefix}", asyncio.Lock())
        async with lock:
            executable = self._executable(prefix)
            if executable is not None:
                return str(executable)
            self._require_resources("Installing MPASSIT", "service", "compute")
            logs = directory / "logs"
            logs.mkdir(parents=True, exist_ok=True)
            download = self._download_mpassit(
                str(directory),
                executor=["service"],
                stdout=str(logs / "mpassit_download.stdout"),
                stderr=str(logs / "mpassit_download.stderr"),
            )
            build = self._build_mpassit(
                str(directory),
                executor=["compute"],
                stdout=str(logs / "mpassit_build.stdout"),
                stderr=str(logs / "mpassit_build.stderr"),
                inputs=[download],
            )
            # The build runs once the download ends, even if the wait is
            # cancelled, so a cancelled wait waits for it too
            for stage, future in (("download", download), ("build", build)):
                try:
                    await wait_for_task(future, also=[build])
                except BashExitFailure as e:
                    raise RuntimeError(
                        f"MPASSIT {stage} failed (exit {e.exitcode}), see "
                        f"{logs}/mpassit_{stage}.stderr"
                    ) from e
                except Exception as e:
                    raise RuntimeError(f"MPASSIT {stage} failed: {e}") from e
            executable = self._executable(prefix)
            if executable is None:
                raise RuntimeError(
                    f"The MPASSIT build finished but {prefix} has no mpassit, see "
                    f"{logs}/mpassit_build.stderr"
                )
            return str(executable)

    # Running MPASSIT

    @python_task
    def _run_time(
        self,
        config: dict[str, Any],
        start: str,
        when: str,
        lists: dict[str, str],
    ) -> dict[str, Any]:
        """Run MPASSIT on one time of a forecast, on ``mpi``.

        Parameters
        ----------
        config : dict
            uwtools' MPASSIT configuration, as ``_mpassit.config_of()`` makes
            it, whose run directory is made here
        start : str
            The forecast's start, as its record has it
        when : str
            The time's stamp
        lists : dict
            The variable lists to write in the run directory, by name

        Returns
        -------
        dict
            ``{}``, or ``{"error": ...}``, since the exception does not cross
            the executor as it is raised. It imports no numpy, which the
            resource's environment may give another Python's of, as
            spack-stack's ESMF does.
        """
        from uwtools.api.mpassit import MPASSIT

        try:
            rundir = Path(config["mpassit"]["rundir"])
            rundir.mkdir(parents=True)
            for name, text in lists.items():
                (rundir / name).write_text(text)
            cycle = dt.datetime.fromisoformat(start.rstrip("Z"))
            leadtime = _mpassit.time_of(when) - cycle
            output = Path(
                config["mpassit"]["namelist"]["update_values"]["config"]["output_file"]
            )
            driver = MPASSIT(cycle=cycle, leadtime=leadtime, config=config)
            # uwtools writes the done file only if MPASSIT exits 0
            if not driver.run().ready or not output.is_file():
                log = _tail(rundir / "runscript.mpassit.out")
                return {
                    "error": f"MPASSIT failed at {when}. The end of its log:\n{log}"
                }
            return {}
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}

    @staticmethod
    def _md5(path: Path) -> str:
        """Return a file's MD5, as hex.

        Parameters
        ----------
        path : Path
            The file

        Returns
        -------
        str
            Its MD5
        """
        digest = hashlib.md5(usedforsecurity=False)
        with open(path, "rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _read_forecast(forecast_dir: Path) -> dict[str, Any]:
        """Return a forecast's record and its initial conditions' record.

        Parameters
        ----------
        forecast_dir : Path
            The ``run_dir`` of the forecast

        Returns
        -------
        dict
            The forecast's ``record``, its ``init`` file and the mesh's
            ``graph``

        Raises
        ------
        ValueError
            If it has no run of the forecast, or its files are not there.
        """
        try:
            record = json.loads((forecast_dir / "forecast.json").read_text())
            history = [str(name) for name in record["history"]]
            diagnostics = [str(name) for name in record["diagnostics"]]
            start = str(record["start"])
            ics = json.loads((Path(record["ics"]) / "ics.json").read_text())
            init = Path(ics["init"])
            static = Path(ics["static"])
        except (OSError, ValueError, KeyError, TypeError):
            raise ValueError(
                f"{forecast_dir} has no run of a forecast. Run the forecast first"
            ) from None
        missing = [
            name
            for name in (*history, *diagnostics, str(init))
            if not os.path.isfile(name)
        ]
        if missing:
            raise ValueError(
                f"The forecast in {forecast_dir} is missing {len(missing)} of its "
                f"files, such as {missing[0]}. Run it again"
            )
        graph = static.with_name(static.name[: -len(".static.nc")] + ".graph.info")
        return {
            "history": history,
            "diagnostics": diagnostics,
            "start": start,
            "init": str(init),
            "graph": str(graph),
        }

    @staticmethod
    def _ranks(request: dict[str, Any], graph: str) -> int:
        """Return the ranks a request asks for, checked against the mesh.

        Parameters
        ----------
        request : dict
            The request
        graph : str
            The mesh's graph file

        Returns
        -------
        int
            The ranks

        Raises
        ------
        ValueError
            If it is not a positive integer, or is more than one and the mesh
            has no partition for it.
        """
        ranks = request.get("ranks", 1)
        if isinstance(ranks, bool) or not isinstance(ranks, int) or ranks < 1:
            raise ValueError(f"ranks must be a positive integer, got {ranks!r}")
        if ranks > 1 and not Path(f"{graph}.part.{ranks}").is_file():
            raise ValueError(
                f"{ranks} ranks need the mesh's partition {graph}.part.{ranks}. "
                f"Make it with partition_mesh({graph!r}, {ranks})"
            )
        return ranks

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
            isinstance(entry, dict) and os.path.isfile(str(entry.get("path")))
            for entry in outputs
        ):
            return None
        return record

    @agent_action
    async def run_mpassit(
        self, request: dict[str, Any], overwrite: bool = False
    ) -> dict[str, Any]:
        """Interpolate a forecast to a regular grid, unless it is interpolated.

        MPASSIT reads each time the forecast wrote both a history and a
        diagnostics file, through uwtools' MPASSIT driver, on the ``mpi``
        resource, and writes it on the target grid in WRF's form, which UPP
        reads, as ``mpassit.<YYYY-MM-DD_HH.MM.SS>.nc`` in ``run_dir``. The
        times run at once, each in a directory of its own. MPASSIT is built
        first if it is not built in ``mpassit_dir``.

        MPASSIT's variable lists are RRFS's, so the variables the forecast's
        files do not have are left out of them, and the record lists them. A
        regional mesh's default target grid is a Lambert conformal grid at the
        mesh's finest spacing, about the center of its interior cells, as
        large as they cover, and a global mesh's is a global latitude-longitude
        grid, near the mesh's spacing. The agent reads the mesh and the files' variables with
        numpy and netCDF4, so it needs the ``mpas`` extra.

        MPASSIT runs in a new directory beside ``run_dir``, which takes its
        place once every time is done, so a run that fails leaves ``run_dir``
        as it was. ``run_dir`` gets ``mpassit.json``, which records what the
        run read and made. A run of the same forecast, target grid and MPASSIT
        is reused.

        Parameters
        ----------
        request : dict
            * ``forecast``: the ``run_dir`` of the forecast
            * ``mpassit_dir``: the directory MPASSIT is built in, as for
              ``install_mpassit()``
            * ``run_dir``: the directory to run MPASSIT in, such as
              ``<experiment>/<cycle>/mpassit``
            * ``ranks``: the MPI ranks to run each time with, by default 1.
              More than one needs the mesh's partition for that many ranks,
              from ``partition_mesh``.
            * ``target_grid``: optionally, the grid to interpolate to: its
              ``type``, ``"lambert"``, ``"mercator"``, ``"polar"`` or
              ``"lat-lon"``, its ``nx`` and ``ny``, the staggered points in
              each direction, which are one more than the cells, and the
              numbers its projection needs, as MPASSIT's namelist names them,
              such as ``dx``, ``dy``, ``ref_lat``, ``ref_lon``, ``truelat1``,
              ``truelat2`` and ``stand_lon``, and ``is_regional``
        overwrite : bool, optional
            Whether to run MPASSIT again, even if it has run on the forecast,
            by default False

        Returns
        -------
        dict
            The run's record, as ``mpassit.json`` holds it: the ``mpassit``
            built, its ``repository`` and ``commit``, the ``forecast`` and the
            MD5 of its record, ``forecast_md5``, the ``target_grid``, the
            variables left out of each list, ``dropped``, and the ``outputs``,
            each file's ``path``, ``time`` and the ``missing`` values of each
            variable that has any. The result also has ``run_dir``,
            ``record``, the path of ``mpassit.json``, and ``reused``.

        Raises
        ------
        ValueError
            If the request is invalid, the forecast is not there, or ``ranks``
            is more than one and the mesh has no partition for it.
        FileExistsError
            If ``run_dir`` holds something that is not a run of MPASSIT.
        RuntimeError
            If a resource is not defined, MPASSIT cannot be built, or MPASSIT
            fails. The message has the end of its log.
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
        forecast_dir = self._path(request.get("forecast"), "forecast")
        mpassit_dir = self._path(request.get("mpassit_dir"), "mpassit_dir")
        run_dir = self._path(request.get("run_dir"), "run_dir")
        grid = (
            _mpassit.check_grid(request["target_grid"])
            if "target_grid" in request
            else None
        )
        forecast = self._read_forecast(forecast_dir)
        ranks = self._ranks(request, forecast["graph"])
        times = _mpassit.times(forecast["history"], forecast["diagnostics"])
        if grid is None:
            grid = await asyncio.to_thread(_mpassit.derive_grid, forecast["init"])
        record_path = run_dir / RECORD
        wanted = {
            "step": "mpassit",
            "mpassit": {"repository": REPOSITORY, "commit": COMMIT},
            "forecast": str(forecast_dir),
            "forecast_md5": self._md5(forecast_dir / "forecast.json"),
            "target_grid": grid,
        }
        lock = self._locks.setdefault(f"run:{run_dir}", asyncio.Lock())
        async with lock:
            if run_dir.exists() and not record_path.is_file():
                if not run_dir.is_dir() or any(run_dir.iterdir()):
                    raise FileExistsError(
                        f"{run_dir} holds something that is not a run of MPASSIT, so "
                        "it is not replaced. Choose another run_dir, or empty it"
                    )
            result = {"run_dir": str(run_dir), "record": str(record_path)}
            if not overwrite:
                kept = self._reusable(record_path, wanted)
                if kept is not None:
                    return {**kept, **result, "reused": True}
            self._require_resources("Running MPASSIT", "service", "compute", "mpi")
            executable = await self.install_mpassit(str(mpassit_dir))
            parm = self._prefix(mpassit_dir) / "share" / "parm"
            # The variables of the first time's files are those of all of them,
            # which one run of the forecast wrote
            lists, dropped = _mpassit.filter_lists(
                parm,
                await asyncio.to_thread(_mpassit.variables, times[0]["history"]),
                await asyncio.to_thread(_mpassit.variables, times[0]["diagnostics"]),
            )
            partition = f"{forecast['graph']}.part.{ranks}" if ranks > 1 else None
            build = run_dir.with_name(f".{run_dir.name}.new-{uuid.uuid4().hex[:8]}")
            build.mkdir(parents=True)
            try:
                futures = []
                for entry in times:
                    name = _mpassit.output_name(entry["stamp"])
                    config = _mpassit.config_of(
                        grid,
                        {
                            "grid": forecast["init"],
                            "history": entry["history"],
                            "diagnostics": entry["diagnostics"],
                            "partition": partition,
                        },
                        str(build / name),
                        executable,
                        str(build / entry["stamp"]),
                    )
                    futures.append(
                        self._run_time(
                            config,
                            forecast["start"],
                            entry["stamp"],
                            lists,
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
                    raise RuntimeError(f"Running MPASSIT failed: {errors[0]}")
                # Read in a thread, since the files can be large
                missing = [
                    await asyncio.to_thread(
                        _mpassit.missing_values,
                        str(build / _mpassit.output_name(entry["stamp"])),
                    )
                    for entry in times
                ]
                record = {
                    **wanted,
                    "dropped": dropped,
                    "outputs": [
                        {
                            "path": str(run_dir / _mpassit.output_name(entry["stamp"])),
                            "time": _mpassit.time_of(entry["stamp"]).strftime(
                                "%Y-%m-%dT%H:%M:%SZ"
                            ),
                            "missing": counts,
                        }
                        for entry, counts in zip(times, missing)
                    ],
                }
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
            total = sum(sum(entry["missing"].values()) for entry in record["outputs"])
            if total:
                logger.warning(
                    f"MPASSIT's files in {run_dir} have {total} missing values, "
                    f"which {record_path} lists by file and variable"
                )
            return {**record, **result, "reused": False}


@chiltepin_agent()
class MPASSITAgent(_MPASSITBehavior):
    """Deployable agent that builds MPASSIT and interpolates forecasts with it.

    Parameters
    ----------
    build_jobs : int, optional
        How many compiles the build runs at once, by default 4
    ranks_per_node : int, optional
        How many MPI ranks of a run go on each node of the ``mpi`` resource, by
        default all of them on one node
    """
