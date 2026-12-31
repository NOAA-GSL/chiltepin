# SPDX-License-Identifier: Apache-2.0
"""Draw maps of UPP's GRIB2 files, for people to look at."""

import asyncio
import hashlib
import json
import logging
import os
import shlex
import shutil
import sys
import textwrap
import uuid
from pathlib import Path
from typing import Any

import parsl
from parsl.app.errors import BashExitFailure
from parsl.errors import NoDataFlowKernelError

from chiltepin.agents import agent_action, chiltepin_agent
from chiltepin.agents._parsl import wait_for_task
from chiltepin.agents.mpas._plot_mesh import (
    BORDERS,
    COASTLINE,
    REQUIRED_PARTS,
    STATES,
    layer_path,
)
from chiltepin.tasks import bash_task

logger = logging.getLogger(__name__)

# The keys of a request to draw maps
REQUEST_KEYS = frozenset(("upp", "plot_dir", "run_dir"))
RECORD = "plots.json"
# The UPP files the maps read
FILES = ("POSTTWO", "POSTPRS")
# The Natural Earth layers the maps draw
LAYERS = (COASTLINE, BORDERS, STATES)
# What draws the maps, whose checksums say whether earlier maps look the same
_DRAWING = ("maps.yaml", "_specs.py", "_draw.py")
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


def _md5(path: Path) -> str:
    """Return the MD5 checksum of a file."""
    return hashlib.md5(path.read_bytes()).hexdigest()


def drawing_md5() -> str:
    """Return one checksum of what draws the maps: their specs and code.

    Returns
    -------
    str
        The MD5 of ``maps.yaml``, ``_specs.py`` and ``_draw.py``, in turn
    """
    digest = hashlib.md5()
    for name in _DRAWING:
        digest.update(Path(__file__).with_name(name).read_bytes())
    return digest.hexdigest()


class _PlotBehavior:
    """Plot behavior: drawing maps of each time UPP wrote.

    ``install_plotting()`` downloads the map layers and checks that maps can be
    drawn. ``plot_upp()`` draws them, with pygraf's look and maps.
    """

    def __init__(self):
        """Initialize the plot behavior."""
        # Serializes the installs of each plot directory, and the runs in each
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
    def _map_data(plot_dir: Path) -> Path:
        """Return the directory cartopy reads the map layers from."""
        return plot_dir / "natural_earth"

    @classmethod
    def _installed(cls, plot_dir: Path) -> bool:
        """Whether plotting is installed in a directory, and was checked."""
        return (plot_dir / ".installed").is_file()

    # Installing

    @bash_task
    def _download_layers(self, plot_dir: str) -> str:
        """Download the map layers, on ``service``, keeping any already there.

        They are downloaded with only the standard library, so ``service`` does
        not need the ``chiltepin[plots]`` extra.

        Parameters
        ----------
        plot_dir : str
            The directory plotting is installed in

        Returns
        -------
        str
            The script
        """
        code = (
            "import sys; from pathlib import Path; "
            "from chiltepin.agents.mpas._plot_mesh import download_map_data; "
            "download_map_data(Path(sys.argv[1]), layers="
            f"{[tuple(layer) for layer in LAYERS]!r})"
        )
        map_data = self._map_data(Path(plot_dir))
        return textwrap.dedent(
            f"""\
            set -eu -o pipefail
            echo "Started download at $(date)"
            echo "Executing on $(hostname)"
            prefix={shlex.quote(plot_dir)}
            # The install counts again only once the check passes
            mkdir -p "$prefix"
            rm -f "$prefix/.installed"
            {shlex.quote(sys.executable)} -c {shlex.quote(code)} {shlex.quote(str(map_data))}
            echo "Completed download at $(date)"
            """
        )

    @bash_task
    def _check_plotting(self, plot_dir: str) -> str:
        """Check that maps can be drawn on ``compute``, and mark the install.

        The Python of the tasks there must have the ``chiltepin[plots]`` extra,
        and every map layer must be there.

        Parameters
        ----------
        plot_dir : str
            The directory plotting is installed in

        Returns
        -------
        str
            The script
        """
        map_data = self._map_data(Path(plot_dir))
        layers = " ".join(
            shlex.quote(str(layer_path(map_data, layer).with_suffix(suffix)))
            for layer in LAYERS
            for suffix in REQUIRED_PARTS
        )
        python = shlex.quote(sys.executable)
        return textwrap.dedent(
            f"""\
            set -eu -o pipefail
            echo "Started check at $(date)"
            echo "Executing on $(hostname)"
            prefix={shlex.quote(plot_dir)}
            if ! MPLBACKEND=Agg {python} -c "import cartopy, eccodes, matplotlib, numpy"; then
                echo "The Python of the compute resource cannot import the plotting packages. Install chiltepin[plots] in the environment of the compute resource." >&2
                exit 1
            fi
            for layer in {layers}; do
                if [ ! -s "$layer" ]; then
                    echo "Map layer $layer is missing" >&2
                    exit 1
                fi
            done
            # Mark the install complete. The agent only uses a marked install.
            touch "$prefix/.installed"
            echo "Completed check at $(date)"
            """
        )

    @agent_action
    async def install_plotting(self, plot_dir: str) -> None:
        """Download the map layers and check that maps can be drawn, unless done.

        The Natural Earth coastlines, borders and states the maps draw are
        downloaded to ``plot_dir/natural_earth`` on the ``service`` resource,
        since the ``compute`` resource may have no internet access. A check on
        the ``compute`` resource then confirms that its Python has the
        ``chiltepin[plots]`` extra and the layers are in place, and marks the
        install. An experiment's own plot directory, such as
        ``<experiment>/tools/plots``, keeps the experiment self-contained.
        Called by ``plot_upp()`` when it needs it, but can be called earlier.

        Parameters
        ----------
        plot_dir : str
            The directory to install plotting in

        Raises
        ------
        ValueError
            If ``plot_dir`` is not a path.
        RuntimeError
            If the ``service`` or ``compute`` resource is not defined, or the
            download or check fails. The message names the log.
        """
        directory = self._path(plot_dir, "plot_dir")
        lock = self._locks.setdefault(f"install:{directory}", asyncio.Lock())
        async with lock:
            if self._installed(directory):
                return
            self._require_resources("Installing plotting", "service", "compute")
            logs = directory / "logs"
            logs.mkdir(parents=True, exist_ok=True)
            download = self._download_layers(
                str(directory),
                executor=["service"],
                stdout=str(logs / "plot_download.stdout"),
                stderr=str(logs / "plot_download.stderr"),
            )
            check = self._check_plotting(
                str(directory),
                executor=["compute"],
                stdout=str(logs / "plot_check.stdout"),
                stderr=str(logs / "plot_check.stderr"),
                inputs=[download],
            )
            # The check runs once the download ends, even if the wait is
            # cancelled, so a cancelled wait waits for it too
            for stage, future in (("download", download), ("check", check)):
                try:
                    await wait_for_task(future, also=[check])
                except BashExitFailure as e:
                    raise RuntimeError(
                        f"Plotting {stage} failed (exit {e.exitcode}), see "
                        f"{logs}/plot_{stage}.stderr"
                    ) from e
                except Exception as e:
                    raise RuntimeError(f"Plotting {stage} failed: {e}") from e
            if not self._installed(directory):
                raise RuntimeError(
                    f"The plotting check finished but {directory} is not marked "
                    f"installed, see {logs}/plot_check.stderr"
                )

    # Drawing

    @bash_task
    def _draw_time(
        self, plot_dir: str, files: dict[str, str], output: str, record: str
    ) -> str:
        """Draw the maps of one time, on ``compute``.

        matplotlib keeps its settings and font cache in ``plot_dir``, not in
        the home directory.

        Parameters
        ----------
        plot_dir : str
            The directory plotting is installed in
        files : dict
            UPP's files of the time, by name
        output : str
            The directory the images are written to
        record : str
            The record the drawing writes

        Returns
        -------
        str
            The script
        """
        arguments = " ".join(
            shlex.quote(f"{name}={path}") for name, path in sorted(files.items())
        )
        map_data = self._map_data(Path(plot_dir))
        return textwrap.dedent(
            f"""\
            set -eu -o pipefail
            echo "Started drawing at $(date)"
            echo "Executing on $(hostname)"
            export MPLBACKEND=Agg
            export MPLCONFIGDIR={shlex.quote(str(Path(plot_dir) / "matplotlib"))}
            export OMP_NUM_THREADS=1
            {shlex.quote(sys.executable)} -m chiltepin.agents.plots._draw --map-data {shlex.quote(str(map_data))} --output {shlex.quote(output)} --record {shlex.quote(record)} {arguments}
            echo "Completed drawing at $(date)"
            """
        )

    @staticmethod
    def _read_upp(upp_dir: Path) -> dict[str, Any]:
        """Return the times of a run of UPP, and their files the maps read.

        Parameters
        ----------
        upp_dir : Path
            The ``run_dir`` of UPP

        Returns
        -------
        dict
            The ``suite`` of the forecast's microphysics, and the ``outputs``,
            each time's ``time`` and its ``files`` the maps read, by name

        Raises
        ------
        ValueError
            If it has no run of UPP, or its files are not there.
        """
        try:
            record = json.loads((upp_dir / "upp.json").read_text())
            suite = str(record["suite"])
            outputs = [
                {
                    "time": str(entry["time"]),
                    "files": {
                        name: str(entry["files"][name])
                        for name in FILES
                        if name in entry["files"]
                    },
                }
                for entry in record["outputs"]
            ]
        except (OSError, ValueError, KeyError, TypeError):
            raise ValueError(f"{upp_dir} has no run of UPP. Run UPP first") from None
        missing = [
            path
            for entry in outputs
            for path in entry["files"].values()
            if not os.path.isfile(path)
        ]
        if missing or not outputs or not all(entry["files"] for entry in outputs):
            raise ValueError(
                f"UPP's run in {upp_dir} is missing some of its files, such as "
                f"{missing[0] if missing else upp_dir}. Run it again"
            )
        return {"suite": suite, "outputs": outputs}

    @staticmethod
    def _reusable(path: Path, wanted: dict[str, Any]) -> dict[str, Any] | None:
        """Return a run's record if it drew what ``wanted`` would, and all of it.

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
            and isinstance(entry.get("images"), dict)
            and all(os.path.isfile(str(image)) for image in entry["images"].values())
            for entry in outputs
        ):
            return None
        return record

    @agent_action
    async def plot_upp(
        self, request: dict[str, Any], overwrite: bool = False
    ) -> dict[str, Any]:
        """Draw maps of each time UPP wrote, unless they are drawn.

        The maps are GSL's pygraf's, with its titles, colors, levels, units and
        overlays: surface and upper-air fields, convection and clouds, from the
        ``POSTTWO`` and ``POSTPRS`` files of UPP's run, in the projection of
        their grid. Each time's maps are drawn at once, on the ``compute``
        resource, as ``<map>_f<hour>.png``, such as ``temp_2m_f006.png``, in
        ``run_dir``. A map whose fields UPP did not write, such as cloud cover
        in a forecast with the WSM6 microphysics, is skipped, and the record says
        why. Plotting is installed first if it is not installed in ``plot_dir``.

        The maps are drawn in a new directory beside ``run_dir``, which takes
        its place once every time is done, so a run that fails leaves
        ``run_dir`` as it was. ``run_dir`` gets ``plots.json``, which records
        what the run read and drew. A run of the same UPP files, drawn the same
        way, is reused.

        Parameters
        ----------
        request : dict
            * ``upp``: the ``run_dir`` of UPP
            * ``plot_dir``: the directory plotting is installed in, as for
              ``install_plotting()``
            * ``run_dir``: the directory to draw the maps in, such as
              ``<experiment>/<cycle>/plots``
        overwrite : bool, optional
            Whether to draw the maps again, even if they are drawn, by default
            False

        Returns
        -------
        dict
            The run's record, as ``plots.json`` holds it: the ``upp`` run and the
            MD5 of its record, ``upp_md5``, the forecast's ``suite``, the MD5 of
            what draws the maps, ``drawing_md5``, and the ``outputs``, each
            time's ``time``, ``forecast_hour``, the ``images`` drawn, by map, and
            the maps ``skipped``, with why. The result also has ``run_dir``,
            ``record``, the path of ``plots.json``, and ``reused``.

        Raises
        ------
        ValueError
            If the request is invalid, or UPP's files are not there.
        FileExistsError
            If ``run_dir`` holds something that is not a run of the maps.
        RuntimeError
            If a resource is not defined, plotting cannot be installed, a
            time's drawing fails, with the end of its log, or no map of a time
            could be drawn, with why.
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
        upp_dir = self._path(request.get("upp"), "upp")
        plot_dir = self._path(request.get("plot_dir"), "plot_dir")
        run_dir = self._path(request.get("run_dir"), "run_dir")
        upp = self._read_upp(upp_dir)
        record_path = run_dir / RECORD
        wanted = {
            "step": "plots",
            "upp": str(upp_dir),
            "upp_md5": _md5(upp_dir / "upp.json"),
            "suite": upp["suite"],
            "drawing_md5": drawing_md5(),
        }
        lock = self._locks.setdefault(f"run:{run_dir}", asyncio.Lock())
        async with lock:
            if run_dir.exists() and not record_path.is_file():
                if not run_dir.is_dir() or any(run_dir.iterdir()):
                    raise FileExistsError(
                        f"{run_dir} holds something that is not a run of the maps, "
                        "so it is not replaced. Choose another run_dir, or empty it"
                    )
            result = {"run_dir": str(run_dir), "record": str(record_path)}
            if not overwrite:
                kept = self._reusable(record_path, wanted)
                if kept is not None:
                    return {**kept, **result, "reused": True}
            self._require_resources("Drawing maps", "service", "compute")
            await self.install_plotting(str(plot_dir))
            build = run_dir.with_name(f".{run_dir.name}.new-{uuid.uuid4().hex[:8]}")
            logs = build / "logs"
            logs.mkdir(parents=True)
            try:
                futures = []
                for index, entry in enumerate(upp["outputs"]):
                    futures.append(
                        self._draw_time(
                            str(plot_dir),
                            entry["files"],
                            str(build),
                            str(build / f".time-{index}.json"),
                            executor=["compute"],
                            stdout=str(logs / f"draw-{index}.stdout"),
                            stderr=str(logs / f"draw-{index}.stderr"),
                        )
                    )
                # In turn, since they all run already, with those after each in
                # its also, so a cancelled wait waits for every one still running
                errors = []
                for index, future in enumerate(futures):
                    try:
                        await wait_for_task(future, also=futures[index + 1 :])
                    except BashExitFailure as e:
                        errors.append(
                            f"Drawing the maps of {upp['outputs'][index]['time']} "
                            f"failed (exit {e.exitcode}). The end of its log:\n"
                            f"{_tail(logs / f'draw-{index}.stderr')}"
                        )
                    except Exception as e:
                        errors.append(
                            f"Drawing the maps of {upp['outputs'][index]['time']} "
                            f"failed: {type(e).__name__}: {e}"
                        )
                if errors:
                    raise RuntimeError(errors[0])
                outputs = []
                for index, entry in enumerate(upp["outputs"]):
                    drawn = json.loads((build / f".time-{index}.json").read_text())
                    (build / f".time-{index}.json").unlink()
                    # A time with no map is not the run of UPP the maps are of
                    if not drawn["images"]:
                        reasons = "; ".join(
                            f"{name}: {why}"
                            for name, why in list(drawn["skipped"].items())[:3]
                        )
                        raise RuntimeError(
                            f"No map of {entry['time']} could be drawn from UPP's "
                            f"files, such as {reasons}"
                        )
                    outputs.append(
                        {
                            "time": entry["time"],
                            "forecast_hour": drawn["forecast_hour"],
                            "images": {
                                name: str(run_dir / Path(path).name)
                                for name, path in drawn["images"].items()
                            },
                            "skipped": drawn["skipped"],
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
class PlotAgent(_PlotBehavior):
    """Deployable agent that draws maps of UPP's GRIB2 files, with pygraf's look."""
