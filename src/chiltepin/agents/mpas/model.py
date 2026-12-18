# SPDX-License-Identifier: Apache-2.0
"""Build MPAS-Atmosphere, and run its init_atmosphere and atmosphere cores."""

import asyncio
import datetime as dt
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
from chiltepin.agents.mpas import _forecast, _initial, _static, _variables
from chiltepin.tasks import bash_task, python_task

logger = logging.getLogger(__name__)

# The MPAS release built by default, the latest when this was written
MPAS_VERSION = "8.4.2"
_VERSION_RE = re.compile(r"(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*)){1,2}")

# The keys of a request to make a mesh's static fields
STATIC_KEYS = frozenset(("mesh", "mpas_dir", "geog_dir", "run_dir", "namelist"))
# The keys of requests to make initial and lateral boundary conditions
ICS_KEYS = frozenset(("static", "ungrib", "mpas_dir", "run_dir", "ranks", "namelist"))
LBCS_KEYS = frozenset(("ics", "ungrib", "mpas_dir", "run_dir", "ranks", "namelist"))
FORECAST_KEYS = frozenset(
    (
        "ics",
        "lbcs",
        "mpas_dir",
        "geog_dir",
        "run_dir",
        "length_hours",
        "history_interval_hours",
        "diagnostics_interval_hours",
        "time_step",
        "physics_suite",
        "ranks",
        "namelist",
    )
)
# The longest path MPAS reads, since it keeps file names in 512 characters
_MAX_PATH = 400


class _ModelBehavior:
    """MPAS model behavior: building MPAS, and running its cores.

    ``install_mpas()`` builds MPAS-Atmosphere's ``init_atmosphere`` and
    ``atmosphere`` cores with MPAS's CMake build, in a directory of an
    experiment's own. ``install_geog()`` downloads the geographical data
    ``init_atmosphere`` interpolates to a mesh, and ``make_static()`` makes a
    mesh's static fields with it, through uwtools' mpas_init driver.
    ``make_ics()`` and ``make_lbcs()`` make a run's initial and lateral boundary
    conditions, and ``forecast()`` runs the model from them, through uwtools'
    MPAS driver.
    """

    # The GEOG datasets, which UCAR publishes at
    # https://www2.mmm.ucar.edu/projects/mpas/. Each is a file to download, its
    # SHA-256, the leading directories its tarball's members have, which are
    # removed, and what it provides in the GEOG directory: directories with an
    # ``index`` file, or a file named ``.nc``.
    _GEOG_DATASETS = {
        "mpas_static": {
            "file": "mpas_static.tar.bz2",
            "sha256": "fd946d3f46ea0ea7a3d49b6cc89822dc3b834c52acb44fabf62d4444dfc2e327",
            "strip": 1,
            "provides": (
                "topo_gmted2010_30s",
                "modis_landuse_20class_30s",
                "soiltype_top_30s",
                "albedo_modis",
                "maxsnowalb_modis",
                "greenfrac_fpar_modis",
                "soilgrids/soilcomp",
                "soilgrids/texture_layer1",
                "soilgrids/texture_layer2",
                "soilgrids/texture_layer3",
                "soilgrids/texture_layer4",
            ),
        },
        "modis_landuse_20class_15s": {
            "file": "modis_landuse_20class_15s.tar.bz2",
            "sha256": "d2e79aaa1a16d638167c7f8815771af35fbc79f3439a151c7a4f959a14d1adac",
            "strip": 0,
            "provides": ("modis_landuse_20class_15s",),
        },
        "bnu_soiltype_top": {
            "file": "bnu_soiltype_top.tar.bz2",
            "sha256": "d9eb40037c83ce2f2721e83975c23fb76d9d464019d6555d0c3cdb941d525e17",
            "strip": 0,
            "provides": ("bnu_soiltype_top",),
        },
        "topo_ugwp": {
            "file": "topo_ugwp.tar.gz",
            "sha256": "5045ef264a52c557a7a1f6a05fc26f367087c53380a3fa3bef10a6daac7498ce",
            "strip": 0,
            "provides": ("topo_ugwp_2.5m", "topo_ugwp_30s"),
        },
        "ugwp_limb_tau": {
            "file": "ugwp_limb_tau.nc",
            "sha256": "559af18fcfce99cc0a64e5535b77326fa132a0aa166149970b03c6210e90e5c5",
            "strip": 0,
            "provides": ("ugwp_limb_tau.nc",),
        },
    }

    # The namelist options the static step sets from the request's paths
    _STATIC_FIXED = (
        ("nhyd_model", "config_init_case"),
        ("data_sources", "config_geog_data_path"),
    )

    # The SHA-256 of the source tarball of each release this agent checks,
    # which GitHub lists in the release's notes
    _SOURCE_SHA256 = {
        "8.4.2": "03e2d518c2f32eccbfa84a48d2c7efa223967819f4f72856f36b87c3b1a796f5",
    }

    def __init__(
        self,
        mpas_version: str = MPAS_VERSION,
        build_jobs: int = 4,
        ranks_per_node: int | None = None,
    ):
        """Initialize the MPAS model behavior.

        Parameters
        ----------
        mpas_version : str, optional
            The MPAS release to build, by default the latest when this was
            written, ``"8.4.2"``
        build_jobs : int, optional
            How many compiles the build runs at once, by default 4
        ranks_per_node : int, optional
            How many MPI ranks of a run go on each node of the ``mpi``
            resource, by default all of them on one node

        Raises
        ------
        ValueError
            If ``mpas_version`` is not a release number from 8.0 on, such as
            ``"8.4.2"``, ``build_jobs`` is not a whole number from 1 to 64, or
            ``ranks_per_node`` is not a positive integer.
        """
        if (
            not isinstance(mpas_version, str)
            or not _VERSION_RE.fullmatch(mpas_version)
            # Releases before MPAS 8 are not supported
            or int(mpas_version.split(".")[0]) < 8
        ):
            raise ValueError(
                "mpas_version must be a release number from 8.0 on, "
                f'such as "{MPAS_VERSION}", got {mpas_version!r}'
            )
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
        self.mpas_version = mpas_version
        self.build_jobs = build_jobs
        self.ranks_per_node = ranks_per_node
        # Serializes the builds of each MPAS directory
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

    def _prefix(self, mpas_dir: Path) -> Path:
        """Return the directory this agent's MPAS version is installed in."""
        return mpas_dir / self.mpas_version

    @staticmethod
    def _executables(prefix: Path) -> dict[str, str] | None:
        """Return a finished install's prefix and programs, or None if it lacks any."""
        if not (prefix / ".installed").is_file():
            return None
        # An install made before the Registry was kept is built again
        if not (prefix / _variables.REGISTRY).is_file():
            return None
        found = {"prefix": str(prefix)}
        for name, program in (
            ("init_atmosphere", "mpas_init_atmosphere"),
            ("atmosphere", "mpas_atmosphere"),
        ):
            path = prefix / "bin" / program
            if not (path.is_file() and os.access(path, os.X_OK)):
                return None
            found[name] = str(path)
        return found

    # Installing

    @bash_task
    def _download_mpas(self, mpas_dir: str) -> str:
        """Download MPAS's source, its data tables and its externals, on ``service``.

        The source is checked against the release's published SHA-256 if this
        agent knows it, and the checksums of both downloads are recorded for the
        build. MPAS's CMake runs MPAS's ``checkout_externals`` each time it is
        configured, which clones the repositories ``Externals.cfg`` lists and
        fetches from GitHub even if they are there. So the externals are checked
        out here, where there is internet access, and ``checkout_externals`` is
        then replaced by a script that does nothing, so the build needs no
        network. That assumes MPAS's CMake uses the script only to check out
        those repositories, which has been checked for 8.4.2.
        """
        version = self.mpas_version
        major = version.split(".")[0]
        source = f"{mpas_dir}/src-{version}"
        data = f"{mpas_dir}/data-{version}"
        externals = f"{mpas_dir}/externals-{version}.txt"
        model_url = f"https://github.com/MPAS-Dev/MPAS-Model/archive/refs/tags/v{version}.tar.gz"
        # MPAS's CMake build uses the MPAS-Data tag of its major version
        data_url = (
            f"https://github.com/MPAS-Dev/MPAS-Data/archive/refs/tags/v{major}.0.tar.gz"
        )
        expected = self._SOURCE_SHA256.get(version, "")
        return textwrap.dedent(
            f"""\
            set -eu -o pipefail
            echo "Started download at $(date)"
            echo "Executing on $(hostname)"
            source={shlex.quote(source)}
            data={shlex.quote(data)}
            externals={shlex.quote(externals)}
            rm -rf "$source" "$data"
            mkdir -p "$source" "$data"
            # url, directory, file to record the checksum in, and the checksum it
            # must have, or nothing
            fetch() {{
                cd "$2"
                wget -T 30 -t 3 -O download.tar.gz "$1"
                sum=$(sha256sum download.tar.gz | cut -d' ' -f1)
                if [ -n "$4" ] && [ "$sum" != "$4" ]; then
                    echo "$1 has SHA-256 $sum, not the expected $4" >&2
                    rm -f download.tar.gz
                    exit 1
                fi
                echo "$sum" > "$3"
                tar --strip-components=1 -xzf download.tar.gz
                rm download.tar.gz
            }}
            fetch {shlex.quote(model_url)} "$source" "$source.sha256" {shlex.quote(expected)}
            fetch {shlex.quote(data_url)} "$data" "$data.sha256" ""
            # The externals, as MPAS's CMake checks them out
            core="$source/src/core_atmosphere"
            cd "$core/physics"
            "$core/tools/manage_externals/checkout_externals" --externals "$core/Externals.cfg"
            for path in $(sed -n 's|^local_path *= *\\./||p' "$core/Externals.cfg"); do
                if [ ! -e "$path/.git" ]; then
                    echo "checkout_externals left no git checkout in $core/physics/$path" >&2
                    exit 1
                fi
                commit=$(git -C "$path" rev-parse HEAD)
                echo "$path $commit"
            done > "$externals"
            # Now that they are there, the build must not try to check them out again
            printf '#!/bin/sh\\nexit 0\\n' > "$core/tools/manage_externals/checkout_externals"
            echo "Completed download at $(date)"
            """
        )

    @bash_task
    def _build_mpas(self, mpas_dir: str) -> str:
        """Build both cores with MPAS's CMake build, on ``compute``, and install them.

        CMake finds the compilers, MPI and PnetCDF in the resource's
        environment. MPAS brings its own I/O library, SMIOL, so no PIO is
        needed. Everything else it needs was downloaded by ``_download_mpas()``,
        so the build needs no network and no git.
        """
        version = self.mpas_version
        return textwrap.dedent(
            f"""\
            set -eu -o pipefail
            echo "Started build at $(date)"
            echo "Executing on $(hostname)"
            root={shlex.quote(mpas_dir)}
            source="$root/src-{version}"
            data="$root/data-{version}"
            prefix="$root/{version}"
            # Start from an empty prefix so a failed earlier install leaves nothing
            rm -rf "$prefix"
            cd "$source"
            rm -rf _build
            # MPAS's CMake would download the MPAS-Data tables, so it is told where
            # they are, and not to download
            cmake -S . -B _build -DCMAKE_INSTALL_PREFIX="$prefix" \\
                '-DMPAS_CORES=atmosphere;init_atmosphere' \\
                -DFETCHCONTENT_SOURCE_DIR_MPAS_DATA="$data" \\
                -DFETCHCONTENT_FULLY_DISCONNECTED=ON
            cmake --build _build -j {self.build_jobs}
            cmake --install _build
            for program in mpas_init_atmosphere mpas_atmosphere; do
                if [ ! -x "$prefix/bin/$program" ]; then
                    echo "The build installed no $program in $prefix/bin" >&2
                    ls -l "$prefix/bin" >&2 || true
                    exit 1
                fi
            done
            # The Registry of the atmosphere core, with the physics ones it
            # includes, which lists every variable this MPAS has. The forecast
            # reads it to know which variables it can ask the streams to write.
            registry=$(find _build -path '*/core_atmosphere/*' -name Registry_processed.xml | head -n 1)
            if [ -z "$registry" ]; then
                echo "The build made no Registry_processed.xml for atmosphere" >&2
                exit 1
            fi
            mkdir -p "$(dirname "$prefix/{_variables.REGISTRY}")"
            cp "$registry" "$prefix/{_variables.REGISTRY}"
            # The ID, version and path of the compiler CMake found for a language.
            # A command substitution does not stop the script when it fails, so
            # the callers assign its output, which does.
            describe() {{
                local lang="$1" file id version path
                file=$(ls _build/CMakeFiles/*/CMake"$lang"Compiler.cmake | head -n 1) || return 1
                [ -n "$file" ] || return 1
                id=$(sed -n 's/^set(CMAKE_'"$lang"'_COMPILER_ID "\\(.*\\)")$/\\1/p' "$file")
                version=$(sed -n 's/^set(CMAKE_'"$lang"'_COMPILER_VERSION "\\(.*\\)")$/\\1/p' "$file")
                path=$(sed -n 's/^set(CMAKE_'"$lang"'_COMPILER "\\(.*\\)")$/\\1/p' "$file")
                if [ -z "$id" ] || [ -z "$version" ] || [ -z "$path" ]; then
                    echo "CMake's $file does not name the $lang compiler" >&2
                    return 1
                fi
                echo "$id $version $path"
            }}
            fortran=$(describe Fortran)
            c=$(describe C)
            # Mark the install complete, with what it was built from and with
            {{
                echo "MPAS {version}"
                echo "sha256 $(cat "$root/src-{version}.sha256")"
                echo "data sha256 $(cat "$root/data-{version}.sha256")"
                sed 's/^/external /' "$root/externals-{version}.txt"
                echo "fortran $fortran"
                echo "c $c"
            }} > "$prefix/.installed.tmp"
            mv "$prefix/.installed.tmp" "$prefix/.installed"
            # The source and build are no longer needed. A failed build keeps
            # them to debug.
            cd /
            rm -rf "$source" "$data" "$root/src-{version}.sha256" "$root/data-{version}.sha256" \\
                "$root/externals-{version}.txt" || true
            echo "Completed build at $(date)"
            """
        )

    @bash_task
    def _thompson_tables(self, prefix: str) -> str:
        """Make the Thompson microphysics' tables of an install, on ``compute``.

        MPAS-Data does not have them, so the install's own
        ``mpas_atmosphere_build_tables`` makes them, which MPAS says can take
        up to 20 minutes. They are made in a directory beside the install and
        then moved into its ``share/MPAS/core_atmosphere``, so a run never links
        a table that is partly written.

        Parameters
        ----------
        prefix : str
            The install's directory, ``mpas_dir/<version>``

        Returns
        -------
        str
            The script
        """
        share = f"{prefix}/share/MPAS/core_atmosphere"
        tables = " ".join(_forecast.THOMPSON_TABLES)
        return textwrap.dedent(
            f"""\
            set -eu -o pipefail
            echo "Started the Thompson tables at $(date)"
            echo "Executing on $(hostname)"
            prefix={shlex.quote(prefix)}
            share={shlex.quote(share)}
            work=$(mktemp -d "$prefix.thompson.XXXXXX")
            trap 'rm -rf "$work"' EXIT
            cd "$work"
            "$prefix/bin/mpas_atmosphere_build_tables"
            for table in {tables}; do
                if [ ! -s "$table" ]; then
                    echo "mpas_atmosphere_build_tables made no $table" >&2
                    exit 1
                fi
            done
            mv {tables} "$share/"
            echo "Completed the Thompson tables at $(date)"
            """
        )

    async def _ensure_thompson_tables(self, prefix: Path) -> None:
        """Make an install's Thompson tables, unless it has them.

        Parameters
        ----------
        prefix : Path
            The install's directory, ``mpas_dir/<version>``

        Raises
        ------
        RuntimeError
            If the ``compute`` resource is not defined, or the tables cannot be
            made. The message names the log.
        """
        share = prefix / "share" / "MPAS" / "core_atmosphere"
        lock = self._install_locks.setdefault(f"thompson:{prefix}", asyncio.Lock())
        async with lock:
            if _forecast.has_thompson_tables(str(share)):
                return
            self._require_resources("Making the Thompson tables", "compute")
            logs = prefix.parent / "logs"
            logs.mkdir(parents=True, exist_ok=True)
            task = self._thompson_tables(
                str(prefix),
                executor=["compute"],
                stdout=str(logs / "thompson_tables.stdout"),
                stderr=str(logs / "thompson_tables.stderr"),
            )
            try:
                await wait_for_task(task)
            except BashExitFailure as e:
                raise RuntimeError(
                    f"Making the Thompson tables failed (exit {e.exitcode}), see "
                    f"{logs}/thompson_tables.stderr"
                ) from e
            except Exception as e:
                raise RuntimeError(f"Making the Thompson tables failed: {e}") from e
            if not _forecast.has_thompson_tables(str(share)):
                raise RuntimeError(
                    f"Making the Thompson tables finished but {share} lacks them, "
                    f"see {logs}/thompson_tables.stderr"
                )

    @agent_action
    async def install_mpas(self, mpas_dir: str) -> dict[str, str]:
        """Download and build MPAS in a directory, unless it is built there.

        The MPAS release, the MPAS-Data tables and the physics repositories it
        needs are downloaded on the ``service`` resource, and MPAS is built on
        the ``compute`` resource, in ``mpas_dir/<version>``, with MPAS's CMake
        build. Both cores are built: ``init_atmosphere``, which makes a mesh's
        static fields and a run's initial and boundary conditions, and
        ``atmosphere``, the model. An experiment's own MPAS directory, such as
        ``<experiment>/tools/mpas``, keeps the experiment self-contained.

        Parameters
        ----------
        mpas_dir : str
            The directory to build MPAS in

        Returns
        -------
        dict
            The ``prefix`` MPAS is installed in, and the paths of its
            ``init_atmosphere`` and ``atmosphere`` programs

        Raises
        ------
        ValueError
            If ``mpas_dir`` is not a path.
        RuntimeError
            If the ``service`` or ``compute`` resource is not defined, or the
            download or build fails. The message names the log.
        """
        directory = self._path(mpas_dir, "mpas_dir")
        prefix = self._prefix(directory)
        lock = self._install_locks.setdefault(str(prefix), asyncio.Lock())
        async with lock:
            programs = self._executables(prefix)
            if programs is not None:
                return programs
            self._require_resources("Installing MPAS", "service", "compute")
            logs = directory / "logs"
            logs.mkdir(parents=True, exist_ok=True)
            download = self._download_mpas(
                str(directory),
                executor=["service"],
                stdout=str(logs / "mpas_download.stdout"),
                stderr=str(logs / "mpas_download.stderr"),
            )
            build = self._build_mpas(
                str(directory),
                executor=["compute"],
                stdout=str(logs / "mpas_build.stdout"),
                stderr=str(logs / "mpas_build.stderr"),
                inputs=[download],
            )
            # The build runs once the download ends, even if the wait is
            # cancelled, so a cancelled wait waits for it too
            for stage, future in (("download", download), ("build", build)):
                try:
                    await wait_for_task(future, also=[build])
                except BashExitFailure as e:
                    raise RuntimeError(
                        f"MPAS {stage} failed (exit {e.exitcode}), see "
                        f"{logs}/mpas_{stage}.stderr"
                    ) from e
                except Exception as e:
                    raise RuntimeError(f"MPAS {stage} failed: {e}") from e
            programs = self._executables(prefix)
            if programs is None:
                raise RuntimeError(
                    f"The MPAS build finished but {prefix} lacks its programs, see "
                    f"{logs}/mpas_build.stderr"
                )
            return programs

    # GEOG data

    @staticmethod
    def _geog_has(geog: Path, entry: str) -> bool:
        """Return whether a dataset's directory, with its index, or file is there."""
        if entry.endswith(".nc"):
            return (geog / entry).is_file()
        return (geog / entry / "index").is_file()

    def _geog_missing(self, geog: Path, names: list[str]) -> list[str]:
        """Return those of the datasets that ``geog`` does not have.

        A dataset is there if its files are. But an interrupted download leaves
        ``.downloading``, and the datasets it was extracting may be partly
        there, so then only the datasets ``.installed`` lists are.
        """
        try:
            lines = (geog / ".installed").read_text().splitlines()
        except OSError:
            lines = []
        installed = {line.split(" ")[0] for line in lines}
        interrupted = (geog / ".downloading").exists()
        return [
            name
            for name in names
            if (interrupted and name not in installed)
            or not all(
                self._geog_has(geog, e) for e in self._GEOG_DATASETS[name]["provides"]
            )
        ]

    @bash_task
    def _download_geog(self, geog_dir: str, names: list[str]) -> str:
        """Download and unpack GEOG datasets into a directory, on ``service``.

        Each download is checked against its SHA-256, and a mismatch removes it
        and fails. ``.downloading`` is there while the script runs, and
        ``.installed`` lists each dataset with its checksum once it is unpacked.
        """
        entries = [
            ":".join(
                (
                    name,
                    self._GEOG_DATASETS[name]["file"],
                    self._GEOG_DATASETS[name]["sha256"],
                    str(self._GEOG_DATASETS[name]["strip"]),
                )
            )
            for name in names
        ]
        return textwrap.dedent(
            f"""\
            set -eu -o pipefail
            echo "Started download at $(date)"
            echo "Executing on $(hostname)"
            geog={shlex.quote(geog_dir)}
            mkdir -p "$geog"
            cd "$geog"
            touch .downloading
            # name, file, SHA-256 and the leading directories to remove
            fetch() {{
                local name="$1" file="$2" sha="$3" strip="$4" sum
                echo "Downloading $name"
                wget -nv -T 30 -t 3 -O ".download.$file" "https://www2.mmm.ucar.edu/projects/mpas/$file"
                sum=$(sha256sum ".download.$file" | cut -d' ' -f1)
                if [ "$sum" != "$sha" ]; then
                    echo "$file has SHA-256 $sum, not the expected $sha" >&2
                    rm -f ".download.$file"
                    exit 1
                fi
                case "$file" in
                    *.tar.*)
                        tar -xf ".download.$file" --strip-components="$strip" --exclude='._*'
                        rm -f ".download.$file"
                        ;;
                    *)
                        mv ".download.$file" "$file"
                        ;;
                esac
                {{
                    grep -v "^$name " .installed 2>/dev/null || true
                    echo "$name sha256 $sum"
                }} > .installed.tmp
                mv .installed.tmp .installed
            }}
            for entry in {shlex.join(entries)}; do
                IFS=: read -r name file sha strip <<< "$entry"
                fetch "$name" "$file" "$sha" "$strip"
            done
            rm -f .downloading
            echo "Completed download at $(date)"
            """
        )

    @agent_action
    async def install_geog(
        self, geog_dir: str, datasets: list[str] | None = None
    ) -> dict[str, Any]:
        """Download the geographical data MPAS interpolates to a mesh, unless it is there.

        The default datasets, UCAR's ``mpas_static`` bundle, are about 2.3 GB to
        download and 30 GB unpacked. They are downloaded on the ``service``
        resource, checked against their published SHA-256, and unpacked into
        ``geog_dir``. A dataset that is already in ``geog_dir``, such as in a
        site's copy, is not downloaded. ``geog_dir`` has no default, since
        experiments can share one. Run one install of a directory at a time.

        Parameters
        ----------
        geog_dir : str
            The directory the data is in, or is downloaded to
        datasets : list of str, optional
            Optional datasets to have as well, from ``"modis_landuse_20class_15s"``,
            ``"bnu_soiltype_top"``, ``"topo_ugwp"`` and ``"ugwp_limb_tau"``.
            ``make_static()`` installs the ones its options read.

        Returns
        -------
        dict
            The ``geog_dir`` and the ``datasets`` it has, the default one first

        Raises
        ------
        ValueError
            If ``geog_dir`` is not a path, or ``datasets`` names an unknown dataset.
        RuntimeError
            If the ``service`` resource is not defined, or the download fails.
            The message names the log.
        """
        directory = self._path(geog_dir, "geog_dir")
        optional = [name for name in self._GEOG_DATASETS if name != "mpas_static"]
        if datasets is None:
            datasets = []
        if (
            not isinstance(datasets, (list, tuple))
            or not all(isinstance(name, str) for name in datasets)
            or not set(datasets) <= set(optional)
        ):
            raise ValueError(
                f"datasets must be a list of names from {', '.join(optional)}, "
                f"got {datasets!r}"
            )
        names = ["mpas_static"] + [name for name in optional if name in datasets]
        lock = self._install_locks.setdefault(f"geog:{directory}", asyncio.Lock())
        async with lock:
            missing = self._geog_missing(directory, names)
            if missing:
                self._require_resources("Installing GEOG data", "service")
                logs = directory / "logs"
                logs.mkdir(parents=True, exist_ok=True)
                future = self._download_geog(
                    str(directory),
                    missing,
                    executor=["service"],
                    stdout=str(logs / "geog_download.stdout"),
                    stderr=str(logs / "geog_download.stderr"),
                )
                try:
                    await wait_for_task(future)
                except BashExitFailure as e:
                    raise RuntimeError(
                        f"The GEOG download failed (exit {e.exitcode}), see "
                        f"{logs}/geog_download.stderr"
                    ) from e
                except Exception as e:
                    raise RuntimeError(f"The GEOG download failed: {e}") from e
                if self._geog_missing(directory, names):
                    raise RuntimeError(
                        f"The GEOG download finished but {directory} lacks "
                        f"{', '.join(self._geog_missing(directory, names))}, see "
                        f"{logs}/geog_download.stderr"
                    )
            return {"geog_dir": str(directory), "datasets": names}

    # Running init_atmosphere

    @staticmethod
    def _check_run_dir(run_dir: Path, record_name: str) -> None:
        """Refuse a ``run_dir`` that holds something other than a run of the step.

        Raises
        ------
        FileExistsError
            If ``run_dir`` is a file, or a directory that is not empty and has
            no ``record_name``.
        """
        if run_dir.exists() and not (run_dir / record_name).is_file():
            if not run_dir.is_dir() or any(run_dir.iterdir()):
                raise FileExistsError(
                    f"{run_dir} holds something that is not a run of this step, so "
                    "it is not replaced. Choose another run_dir, or empty it"
                )

    def _geometry(self, ranks: int) -> dict[str, int]:
        """Return the task geometry of a run on ``ranks`` ranks of ``mpi``.

        The ranks go on as few nodes as ``ranks_per_node`` allows, or on one.
        """
        per_node = min(self.ranks_per_node or ranks, ranks)
        return {
            "num_nodes": -(-ranks // per_node),
            "num_ranks": ranks,
            "ranks_per_node": per_node,
        }

    @staticmethod
    async def _finished(future: Any, what: str) -> dict[str, Any]:
        """Wait for a run of ``_run_mpas`` and return its record.

        Raises
        ------
        RuntimeError
            If the task fails, or init_atmosphere does, as ``"<what> failed:
            ..."``, with its errors, or the end of its log.
        """
        try:
            made = await wait_for_task(future)
        except Exception as e:
            raise RuntimeError(f"{what} failed: {e}") from e
        if "error" in made:
            raise RuntimeError(f"{what} failed: {made['error']}")
        return made

    @python_task
    def _run_mpas(
        self,
        config: dict[str, Any],
        run_dir: str,
        record: dict[str, Any],
    ) -> dict[str, Any]:
        """Run init_atmosphere or the model on ``mpi``, in a new directory.

        The config's key says which uwtools driver runs: ``mpas_init`` for
        init_atmosphere, and ``mpas`` for the model, atmosphere. The new directory is beside ``run_dir`` and takes its place once the
        step has made the files, so a run that fails leaves ``run_dir`` as it
        was. The files the config's output streams name with a path are
        written under temporary names beside them, and renamed once the step
        succeeds, and the others are written in the run directory. Returns the
        record, which it writes in the run directory as ``<step>.json``, or
        ``{"error": ...}``, since the exception does not cross the executor as
        it is raised.
        """
        from uwtools.api.mpas import MPAS
        from uwtools.api.mpas_init import MPASInit

        key = "mpas" if "mpas" in config else "mpas_init"
        program = {"mpas": "atmosphere", "mpas_init": "init_atmosphere"}[key]
        final = Path(run_dir)
        build = final.with_name(f".{final.name}.new-{uuid.uuid4().hex[:8]}")
        build.mkdir(parents=True)
        moves = []
        try:
            for stream in config[key]["streams"].values():
                if stream["type"] == "output" and os.path.isabs(
                    stream["filename_template"]
                ):
                    name = Path(stream["filename_template"])
                    temp = name.with_name(
                        f".{name.stem}.new-{uuid.uuid4().hex[:8]}{name.suffix}"
                    )
                    moves.append((str(temp), str(name)))
                    stream["filename_template"] = str(temp)
            config[key]["rundir"] = str(build)
            cycle = dt.datetime.fromisoformat(
                record.get("start", "2000-01-01T00:00:00")
            )
            if key == "mpas_init" and "boundary_conditions" not in config[key]:
                # The driver requires boundary conditions, which the static step
                # does not read
                placeholder = build / "boundary"
                placeholder.mkdir()
                (placeholder / "FILE:2000-01-01_00").touch()
                config["mpas_init"]["boundary_conditions"] = {
                    "interval_hours": 1,
                    "length": 0,
                    "offset": 0,
                    "path": str(placeholder),
                }
            driver = (MPAS if key == "mpas" else MPASInit)(cycle=cycle, config=config)
            if not driver.run().ready:
                # Each rank that reports an error writes it to an .err file of
                # its own. The error may never reach the first rank's log,
                # since the first rank to stop ends the whole run.
                errors = sorted(build.glob(f"log.{program}.*.err"))
                if errors:
                    log = _static.tail(str(errors[0]))
                    return {"error": f"{program} failed. Its errors:\n{log}"}
                log = _static.tail(str(build / f"log.{program}.0000.out"))
                return {"error": f"{program} failed. The end of its log:\n{log}"}
            (build / f"{record['step']}.json").write_text(
                json.dumps(record, indent=2) + "\n"
            )
            for temp, name in moves:
                os.replace(temp, name)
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
            for temp, _ in moves:
                Path(temp).unlink(missing_ok=True)

    # Making static fields

    @agent_action
    async def make_static(
        self, request: dict[str, Any], overwrite: bool = False
    ) -> dict[str, Any]:
        """Make a mesh's static fields, unless they are made.

        init_atmosphere interpolates the geographical data in ``geog_dir`` to a
        mesh's cells, through uwtools' mpas_init driver, on the ``mpi`` resource.
        MPAS and the data are installed first if they are not installed. The
        mesh, ``<name>.grid.nc``, is read and ``<name>.static.nc`` is written
        beside it, with ``<name>.static.json``, which records what made it. A
        run is reused if the MPAS version, the options, the data directory and
        the mesh are the same. The step takes about four minutes even for a
        small mesh, since reading the data dominates it.

        The options are fixed here, for the static step, and a request's
        ``namelist`` overrides them. The optional datasets the options read are
        downloaded. With ``config_native_gwd_gsl_static`` the step also writes
        ``<name>.ugwp_oro_data.nc``.

        The files are written under temporary names beside the mesh and
        renamed once the step succeeds. The step runs in a new directory beside
        ``run_dir``, which takes its place when the step succeeds.

        Parameters
        ----------
        request : dict
            * ``mesh``: the path of the mesh, ``<name>.grid.nc``. A
              ``<name>.static.nc`` is returned as it is, as already made.
            * ``mpas_dir``: the directory MPAS is built in, as for ``install_mpas()``
            * ``geog_dir``: the GEOG data directory, as for ``install_geog()``
            * ``run_dir``: the directory to run init_atmosphere in
            * ``namelist``: optionally, init_atmosphere namelist options, as
              ``{group: {option: value}}``, which are not checked.
        overwrite : bool, optional
            Whether to make the files again, even if they are made, by default False

        Returns
        -------
        dict
            The ``static`` file, the ``grid`` it was made from, the
            ``ugwp_oro_data`` file if the options make one, the ``run_dir``, the
            ``record``, and whether it was ``reused``

        Raises
        ------
        ValueError
            If the request is invalid or the mesh is not there.
        FileExistsError
            If the static file exists with no record that matches, or
            ``run_dir`` holds something that is not a run of this step.
        RuntimeError
            If a resource is not defined, MPAS or the data cannot be installed,
            or init_atmosphere fails. The message has its errors, or the end of its log.
        """
        _static.check_request(request, STATIC_KEYS, overwrite)
        mesh = self._path(request.get("mesh"), "mesh")
        if mesh.name.endswith(".static.nc"):
            if not mesh.is_file():
                raise ValueError(f"There is no mesh at {mesh}")
            return {"static": str(mesh), "reused": True}
        if not mesh.name.endswith(".grid.nc") or mesh.name == ".grid.nc":
            raise ValueError(
                f"mesh must be a <name>.grid.nc or <name>.static.nc file, got {mesh}"
            )
        if not mesh.is_file():
            raise ValueError(f"There is no mesh at {mesh}")
        mpas_dir = self._path(request.get("mpas_dir"), "mpas_dir")
        geog_dir = self._path(request.get("geog_dir"), "geog_dir")
        run_dir = self._path(request.get("run_dir"), "run_dir")
        overrides = _static.namelist_overrides(request)
        _static.reject_fixed(overrides, self._STATIC_FIXED)
        name = mesh.name[: -len(".grid.nc")]
        namelist = _static.merge(
            {
                "nhyd_model": {"config_init_case": 7},
                "data_sources": {"config_geog_data_path": f"{geog_dir}/"},
                "preproc_stages": {
                    "config_static_interp": True,
                    "config_native_gwd_static": True,
                    "config_vertical_grid": False,
                    "config_met_interp": False,
                    "config_input_sst": False,
                    "config_frac_seaice": False,
                },
            },
            overrides,
        )
        ugwp = _static.writes_ugwp(namelist)
        static = mesh.with_name(f"{name}.static.nc")
        ugwp_file = mesh.with_name(f"{name}.ugwp_oro_data.nc")
        record_path = mesh.with_name(f"{name}.static.json")
        # The longest name MPAS reads is a temporary file's,
        # ".<name>.ugwp_oro_data.new-<id>.nc", which is less than 40 characters
        # longer than the mesh's
        if len(str(mesh)) + 40 > _MAX_PATH:
            raise ValueError(
                f"The mesh's path is too long for MPAS, which reads paths of "
                f"up to {_MAX_PATH} characters: {mesh}"
            )
        lock = self._install_locks.setdefault(f"static:{mesh}", asyncio.Lock())
        async with lock:
            self._check_run_dir(run_dir, "static.json")
            record = json.loads(
                json.dumps(
                    {
                        "step": "static",
                        "mpas_version": self.mpas_version,
                        "geog_dir": str(geog_dir),
                        "namelist": namelist,
                        "grid": str(mesh),
                        "grid_md5": await asyncio.to_thread(_static.md5, str(mesh)),
                        "run_dir": str(run_dir),
                        "static": str(static),
                        "ugwp_oro_data": str(ugwp_file) if ugwp else None,
                    }
                )
            )
            result = {"static": str(static), "grid": str(mesh)}
            if ugwp:
                result["ugwp_oro_data"] = str(ugwp_file)
            result.update(run_dir=str(run_dir), record=str(record_path))
            if not overwrite and static.exists():
                kept = self._static_reusable(record_path, record)
                if kept is None:
                    raise FileExistsError(
                        f"{static} exists, but {record_path} does not record that this "
                        "step made it and its other files with these options. "
                        "Use overwrite=True to make it again"
                    )
                return {**result, "reused": True}
            self._require_resources("Making static fields", "service", "compute", "mpi")
            programs, _ = await asyncio.gather(
                self.install_mpas(str(mpas_dir)),
                self.install_geog(str(geog_dir), _static.optional_datasets(namelist)),
            )
            config = _static.config_of(
                namelist,
                programs["init_atmosphere"],
                str(mesh),
                str(static),
                str(ugwp_file) if ugwp else None,
            )
            future = self._run_mpas(
                config,
                str(run_dir),
                record,
                executor=["mpi"],
                # The MPAS user guide says to run the static step on one task,
                # which is no slower than on more, as it is limited by reading
                # the data
                chiltepin_task_geometry=self._geometry(1),
            )
            await self._finished(future, "Making static fields")
            record_path.write_text(json.dumps(record, indent=2) + "\n")
            return {**result, "reused": False}

    # Initial and lateral boundary conditions

    @staticmethod
    def _graph(static: Path) -> str:
        """Return the path of the graph file beside a ``<name>.static.nc``."""
        return str(static.with_name(static.name[: -len(".static.nc")] + ".graph.info"))

    @staticmethod
    def _init_ranks(
        request: dict[str, Any], static: Path, graph: str, *paths: Path
    ) -> int:
        """Return the ranks a request asks for, checked against the mesh and paths.

        Raises
        ------
        ValueError
            If it is not a positive integer, is more than one and the mesh has
            no partition for it, or a path is too long for MPAS.
        """
        ranks = request.get("ranks", 1)
        if isinstance(ranks, bool) or not isinstance(ranks, int) or ranks < 1:
            raise ValueError(f"ranks must be a positive integer, got {ranks!r}")
        if ranks > 1 and not Path(f"{graph}.part.{ranks}").is_file():
            raise ValueError(
                f"{ranks} ranks need the mesh's partition {graph}.part.{ranks}. "
                f"Make it with partition_mesh({graph!r}, {ranks})"
            )
        # MPAS keeps the paths it reads in 512 characters, and the partition's
        # name is up to 20 longer than the graph's
        longest = max((str(static), graph, *map(str, paths)), key=len)
        if len(longest) + 20 > _MAX_PATH:
            raise ValueError(
                f"A path is too long for MPAS, which reads paths of up to "
                f"{_MAX_PATH} characters: {longest}"
            )
        return ranks

    @staticmethod
    def _init_reusable(path: Path, wanted: dict[str, Any], files: list[Path]) -> bool:
        """Return whether a run's record is ``wanted`` and its files are there."""
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            return False
        return record == wanted and all(file.is_file() for file in files)

    @agent_action
    async def make_ics(
        self, request: dict[str, Any], overwrite: bool = False
    ) -> dict[str, Any]:
        """Make a run's initial conditions, unless they are made.

        init_atmosphere interpolates the first-guess fields of the run's first
        valid time, which ungrib made, to the mesh's cells and a vertical grid,
        through uwtools' mpas_init driver, on the ``mpi`` resource, and writes
        ``init.nc``. It reads the mesh's static fields, which ``make_static``
        made. Only GFS data is supported. MPAS is installed first if it is
        not installed.

        init_atmosphere runs in a new directory beside ``run_dir``, which takes
        its place when the step succeeds. ``run_dir`` gets ``ics.json``, which
        records what the run read and made. A run with the same options,
        static file and ungrib record is reused.

        Parameters
        ----------
        request : dict
            * ``static``: the path of the mesh's ``<name>.static.nc``
            * ``ungrib``: the path of the ``ungrib.json`` of the run's ungrib
            * ``mpas_dir``: the directory MPAS is built in, as for ``install_mpas()``
            * ``run_dir``: the directory to run init_atmosphere in, such as
              ``<experiment>/<cycle>/make_ics``
            * ``ranks``: the MPI ranks to run with, by default 1. More than one
              needs the mesh's partition for that many ranks, from
              ``partition_mesh``.
            * ``namelist``: optionally, init_atmosphere namelist options, as
              ``{group: {option: value}}``, which are not checked and override
              the agent's, except the ones the paths set.
        overwrite : bool, optional
            Whether to make them again, even if they are made, by default False

        Returns
        -------
        dict
            The ``init`` file, the ``static`` file it was made from, the
            ``run_dir``, the ``record`` and whether it was ``reused``

        Raises
        ------
        ValueError
            If the request is invalid, a file is not there, the ungrib record is
            not of GFS data, or ``ranks`` is more than one and the mesh has no
            partition for it.
        FileExistsError
            If ``run_dir`` holds something that is not a run of this step.
        RuntimeError
            If a resource is not defined, MPAS cannot be installed, or
            init_atmosphere fails. The message has its errors, or the end of its log.
        """
        _static.check_request(request, ICS_KEYS, overwrite)
        static = self._path(request.get("static"), "static")
        mpas_dir = self._path(request.get("mpas_dir"), "mpas_dir")
        run_dir = self._path(request.get("run_dir"), "run_dir")
        ungrib_path = self._path(request.get("ungrib"), "ungrib")
        if not static.name.endswith(".static.nc") or not static.is_file():
            raise ValueError(f"static must be a <name>.static.nc file, got {static}")
        overrides = _static.namelist_overrides(request)
        _static.reject_fixed(overrides, _initial.INIT_FIXED)
        graph = self._graph(static)
        init = run_dir / "init.nc"
        ranks = self._init_ranks(request, static, graph, init)
        ungrib = _initial.read_ungrib(str(ungrib_path))
        namelist = _static.merge(_initial.ics_namelist(graph), overrides)
        record = json.loads(
            json.dumps(
                {
                    "step": "ics",
                    "mpas_version": self.mpas_version,
                    "namelist": namelist,
                    "static": str(static),
                    "static_md5": await asyncio.to_thread(_static.md5, str(static)),
                    "ungrib": str(ungrib_path),
                    "ungrib_md5": ungrib["md5"],
                    "start": ungrib["times"][0].strftime("%Y-%m-%dT%H:%M:%S"),
                    "init": str(init),
                }
            )
        )
        record_path = run_dir / "ics.json"
        result = {
            "init": str(init),
            "static": str(static),
            "run_dir": str(run_dir),
            "record": str(record_path),
        }
        lock = self._install_locks.setdefault(f"init:{run_dir}", asyncio.Lock())
        async with lock:
            self._check_run_dir(run_dir, "ics.json")
            if not overwrite and self._init_reusable(record_path, record, [init]):
                return {**result, "reused": True}
            self._require_resources(
                "Making initial conditions", "service", "compute", "mpi"
            )
            programs = await self.install_mpas(str(mpas_dir))
            config = {
                "mpas_init": {
                    "execution": {
                        "executable": programs["init_atmosphere"],
                        "mpicmd": "$PARSL_MPI_PREFIX",
                    },
                    "namelist": {"update_values": namelist},
                    "streams": _initial.ics_streams(str(static)),
                    "boundary_conditions": _initial.boundary(ungrib, 0),
                }
            }
            future = self._run_mpas(
                config,
                str(run_dir),
                record,
                executor=["mpi"],
                chiltepin_task_geometry=self._geometry(ranks),
            )
            await self._finished(future, "Making initial conditions")
            return {**result, "reused": False}

    @agent_action
    async def make_lbcs(
        self, request: dict[str, Any], overwrite: bool = False
    ) -> dict[str, Any]:
        """Make a run's lateral boundary conditions, unless they are made.

        init_atmosphere interpolates the first-guess fields of each valid time
        of the run, which ungrib made, from the first to the last, to the
        boundary of the mesh the initial conditions were made for, and writes a
        file for each, ``lbc.YYYY-MM-DD_HH.00.00.nc``. It runs through uwtools'
        mpas_init driver, on the ``mpi`` resource. The mesh and the vertical
        levels are those of the initial conditions, which ``make_ics`` made, so
        the two cannot differ. Only GFS data is supported. MPAS is installed
        first if it is not installed.

        init_atmosphere runs in a new directory beside ``run_dir``, which takes
        its place when the step succeeds. ``run_dir`` gets ``lbcs.json``, which
        records what the run read and made. A run with the same options,
        initial conditions and ungrib record is reused.

        Parameters
        ----------
        request : dict
            * ``ics``: the ``run_dir`` of the run's ``make_ics``
            * ``ungrib``: the path of the ``ungrib.json`` of the run's ungrib,
              which must start at the time of the initial conditions and have
              a later one
            * ``mpas_dir``: the directory MPAS is built in, as for ``install_mpas()``
            * ``run_dir``: the directory to run init_atmosphere in, such as
              ``<experiment>/<cycle>/make_lbcs``
            * ``ranks``: the MPI ranks to run with, by default 1. More than one
              needs the mesh's partition for that many ranks, from
              ``partition_mesh``.
            * ``namelist``: optionally, init_atmosphere namelist options, as
              ``{group: {option: value}}``, which are not checked and override
              the agent's, except the ones the paths and the initial
              conditions set.
        overwrite : bool, optional
            Whether to make them again, even if they are made, by default False

        Returns
        -------
        dict
            The ``lbcs`` files, in time order, the initial conditions' ``ics``
            file, the ``run_dir``, the ``record`` and whether it was ``reused``

        Raises
        ------
        ValueError
            If the request is invalid, ``make_ics`` has not run in ``ics``, with
            this agent's MPAS version, the ungrib record is not of GFS data, has
            one time only or does not start when the initial conditions do, or
            ``ranks`` is more than one and the mesh has no partition for it.
        FileExistsError
            If ``run_dir`` holds something that is not a run of this step.
        RuntimeError
            If a resource is not defined, MPAS cannot be installed, or
            init_atmosphere fails. The message has its errors, or the end of its log.
        """
        _static.check_request(request, LBCS_KEYS, overwrite)
        ics_dir = self._path(request.get("ics"), "ics")
        mpas_dir = self._path(request.get("mpas_dir"), "mpas_dir")
        run_dir = self._path(request.get("run_dir"), "run_dir")
        ungrib_path = self._path(request.get("ungrib"), "ungrib")
        overrides = _static.namelist_overrides(request)
        _static.reject_fixed(overrides, _initial.LBC_FIXED)
        ics = self._read_ics(ics_dir)
        init, static = Path(ics["init"]), Path(ics["static"])
        graph = self._graph(static)
        ranks = self._init_ranks(request, static, graph, init)
        ungrib = _initial.read_ungrib(str(ungrib_path))
        times = ungrib["times"]
        start = times[0].strftime("%Y-%m-%dT%H:%M:%S")
        if len(times) < 2 or start != ics["start"]:
            raise ValueError(
                f"{ungrib_path} must start at {ics['start']}, as the initial "
                f"conditions do, and have a later time, but it has {len(times)} "
                f"from {start}"
            )
        step = ungrib["step_hours"]
        hours = int((times[-1] - times[0]).total_seconds() // 3600)
        namelist = _static.merge(
            _initial.lbcs_namelist(ics["namelist"], graph, step), overrides
        )
        files = [run_dir / name for name in _initial.lbc_names(times)]
        record = json.loads(
            json.dumps(
                {
                    "step": "lbcs",
                    "mpas_version": self.mpas_version,
                    "namelist": namelist,
                    "ics": str(ics_dir),
                    "ics_md5": _static.md5(str(ics_dir / "ics.json")),
                    "ungrib": str(ungrib_path),
                    "ungrib_md5": ungrib["md5"],
                    "start": start,
                    "step_hours": step,
                    "lbcs": [str(file) for file in files],
                }
            )
        )
        record_path = run_dir / "lbcs.json"
        result = {
            "lbcs": [str(file) for file in files],
            "ics": str(init),
            "run_dir": str(run_dir),
            "record": str(record_path),
        }
        lock = self._install_locks.setdefault(f"init:{run_dir}", asyncio.Lock())
        async with lock:
            self._check_run_dir(run_dir, "lbcs.json")
            if not overwrite and self._init_reusable(record_path, record, files):
                return {**result, "reused": True}
            self._require_resources(
                "Making lateral boundary conditions", "service", "compute", "mpi"
            )
            programs = await self.install_mpas(str(mpas_dir))
            config = {
                "mpas_init": {
                    "execution": {
                        "executable": programs["init_atmosphere"],
                        "mpicmd": "$PARSL_MPI_PREFIX",
                    },
                    "namelist": {"update_values": namelist},
                    "streams": _initial.lbcs_streams(str(init), step),
                    "boundary_conditions": _initial.boundary(ungrib, hours),
                }
            }
            future = self._run_mpas(
                config,
                str(run_dir),
                record,
                executor=["mpi"],
                chiltepin_task_geometry=self._geometry(ranks),
            )
            await self._finished(future, "Making lateral boundary conditions")
            return {**result, "reused": False}

    # Forecasts

    def _read_ics(self, ics_dir: Path) -> dict[str, Any]:
        """Return the record of a run of ``make_ics``, checked to be usable.

        Raises
        ------
        ValueError
            If ``ics_dir`` has no run of ``make_ics``, its ``init.nc`` is not
            there, or it was made with another MPAS version.
        """
        try:
            ics = json.loads((ics_dir / "ics.json").read_text())
            init = Path(ics["init"])
            str(ics["static"])
            version = ics["mpas_version"]
        except (OSError, ValueError, KeyError, TypeError):
            raise ValueError(
                f"{ics_dir} has no run of make_ics. Make the initial conditions first"
            ) from None
        if not init.is_file() or version != self.mpas_version:
            raise ValueError(
                f"The initial conditions in {ics_dir} are missing, or were made with "
                f"MPAS {version}, not {self.mpas_version}"
            )
        return ics

    @staticmethod
    def _hours(request: dict[str, Any], key: str, default: int | None) -> int:
        """Return a request's whole number of hours, checked to be positive.

        Raises
        ------
        ValueError
            If it is missing and has no default, or is not a positive integer.
        """
        value = request.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(
                f"{key} must be a positive whole number of hours, got {value!r}"
            )
        return value

    @agent_action
    async def forecast(
        self, request: dict[str, Any], overwrite: bool = False
    ) -> dict[str, Any]:
        """Run MPAS-Atmosphere's model from a run's conditions, unless it has run.

        The model, atmosphere, starts from the initial conditions ``make_ics``
        made and, on a regional mesh, reads the lateral boundary conditions
        ``make_lbcs`` made. It runs through uwtools' MPAS driver, on the ``mpi``
        resource, with MPAS's default namelist and the request's physics suite,
        and writes history and diagnostics files in ``run_dir``.
        MPAS is installed first if it is not installed.

        The time step is the longest that divides an hour and is at most 6
        seconds per kilometer of the mesh's finest spacing, with 1% to spare,
        unless the request gives one, which is checked against that limit.
        History and diagnostics files are written from the start, every
        interval, up to the last whole interval of the forecast. The model runs in a new
        directory beside ``run_dir``, which takes its place when it succeeds.
        ``run_dir`` gets ``forecast.json``, which records what the run read and
        made. A run of the same request, conditions and MPAS version is reused.

        The agent reads the initial conditions' mesh spacing with netCDF4, so
        it needs the ``mpas`` extra.

        Parameters
        ----------
        request : dict
            * ``ics``: the ``run_dir`` of the run's ``make_ics``
            * ``lbcs``: the ``run_dir`` of the run's ``make_lbcs``, for a
              regional mesh only, which must reach the end of the forecast
            * ``mpas_dir``: the directory MPAS is built in, as for ``install_mpas()``
            * ``run_dir``: the directory to run the model in, such as
              ``<experiment>/<cycle>/forecast``
            * ``length_hours``: the forecast's length, in hours
            * ``history_interval_hours``: the hours between history files, by
              default 6
            * ``diagnostics_interval_hours``: the hours between diagnostics
              files, by default 1
            * ``time_step``: optionally, the time step, in seconds
            * ``physics_suite``: the physics suite, ``"mesoscale_reference"``,
              MPAS's default, for meshes coarser than convection permits, or
              ``"convection_permitting"``, for finer meshes and meshes refined
              to them, whose Thompson microphysics UPP assumes for MPAS
            * ``ranks``: the MPI ranks to run with, by default 1. More than one
              needs the mesh's partition for that many ranks, from
              ``partition_mesh``.
            * ``geog_dir``: the GEOG data directory, as for ``install_geog()``,
              which the UGWP non-stationary drag, ``config_ngw_scheme``, needs
            * ``namelist``: optionally, namelist options, as
              ``{group: {option: value}}``, which are not checked and override
              MPAS's defaults, except the ones the request sets.
        overwrite : bool, optional
            Whether to run it again, even if it has run, by default False

        Returns
        -------
        dict
            The ``history`` and ``diagnostics`` files, in time order, the
            ``run_dir``, the ``record`` and whether it was ``reused``

        Raises
        ------
        ValueError
            If the request is invalid, the conditions are not there or do not
            fit the forecast, the time step is not stable, or ``ranks`` is more
            than one and the mesh has no partition for it.
        FileExistsError
            If ``run_dir`` holds something that is not a run of a forecast.
        RuntimeError
            If a resource is not defined, MPAS or the GEOG data cannot be
            installed, or the model fails. The message has its errors, or the end of its log.
        """
        _static.check_request(request, FORECAST_KEYS, overwrite)
        ics_dir = self._path(request.get("ics"), "ics")
        mpas_dir = self._path(request.get("mpas_dir"), "mpas_dir")
        run_dir = self._path(request.get("run_dir"), "run_dir")
        length = self._hours(request, "length_hours", None)
        history_hours = self._hours(request, "history_interval_hours", 6)
        diagnostics_hours = self._hours(request, "diagnostics_interval_hours", 1)
        overrides = _static.namelist_overrides(request)
        _static.reject_fixed(overrides, _forecast.FIXED)
        suite = _forecast.check_suite(
            request.get("physics_suite", _forecast.PHYSICS_SUITES[0])
        )
        ics = self._read_ics(ics_dir)
        init, static = Path(ics["init"]), Path(ics["static"])
        graph = self._graph(static)
        # Not in a thread: netCDF4 cannot read files in two threads at once, and
        # this reads a number and the boundary mask
        mesh = _forecast.mesh_of(str(init))
        if "time_step" in request:
            step = _forecast.check_step(request["time_step"], mesh["spacing_m"])
        else:
            step = _forecast.safe_step(mesh["spacing_m"])
        start = dt.datetime.fromisoformat(ics["start"])
        lbcs_dir = None
        lbcs: dict[str, Any] = {}
        if mesh["regional"]:
            if request.get("lbcs") is None:
                raise ValueError(
                    f"The mesh of {init} is regional, so the forecast needs lbcs, "
                    "the run_dir of make_lbcs"
                )
            lbcs_dir = self._path(request.get("lbcs"), "lbcs")
            try:
                lbcs = json.loads((lbcs_dir / "lbcs.json").read_text())
                files = [Path(name) for name in lbcs["lbcs"]]
                lbc_hours = int(lbcs["step_hours"])
                made_from = (lbcs["ics"], lbcs["ics_md5"])
            except (OSError, ValueError, KeyError, TypeError):
                raise ValueError(
                    f"{lbcs_dir} has no run of make_lbcs. Make the boundary "
                    "conditions first"
                ) from None
            if made_from != (str(ics_dir), _static.md5(str(ics_dir / "ics.json"))):
                raise ValueError(
                    f"The boundary conditions in {lbcs_dir} were not made from the "
                    f"initial conditions in {ics_dir}. Make them again with make_lbcs"
                )
            if not all(file.is_file() for file in files):
                raise ValueError(f"The boundary conditions in {lbcs_dir} are missing")
            if (len(files) - 1) * lbc_hours < length:
                raise ValueError(
                    f"The boundary conditions in {lbcs_dir} reach "
                    f"{(len(files) - 1) * lbc_hours} hours, not the {length} of the "
                    "forecast"
                )
        elif "lbcs" in request:
            raise ValueError(
                f"The mesh of {init} is global, so the forecast reads no lbcs"
            )
        namelist = _static.merge(
            {
                "nhyd_model": {"config_dt": float(step)},
                "limited_area": {"config_apply_lbcs": mesh["regional"]},
                "decomposition": {"config_block_decomp_file_prefix": f"{graph}.part."},
                "physics": {"config_physics_suite": suite},
            },
            overrides,
        )
        uses = _forecast.ugwp(namelist)
        orography = static.with_name(
            static.name[: -len(".static.nc")] + ".ugwp_oro_data.nc"
        )
        if uses["orography"] and not orography.is_file():
            raise ValueError(
                f"The UGWP orographic drag reads {orography}, which is not there. "
                "Make it with make_static and config_native_gwd_gsl_static"
            )
        geog_dir = None
        if uses["non_stationary"]:
            geog_dir = self._path(request.get("geog_dir"), "geog_dir")
        # The UGWP files are read from where they are, so their paths are checked too
        ranks = self._init_ranks(
            request,
            static,
            graph,
            init,
            *([orography] if uses["orography"] else []),
            *([geog_dir / "ugwp_limb_tau.nc"] if geog_dir is not None else []),
        )
        history = [
            run_dir / name
            for name in _forecast.output_names(
                "history", _forecast.output_times(start, length, history_hours)
            )
        ]
        diagnostics = [
            run_dir / name
            for name in _forecast.output_names(
                "diag", _forecast.output_times(start, length, diagnostics_hours)
            )
        ]
        record = json.loads(
            json.dumps(
                {
                    "step": "forecast",
                    "mpas_version": self.mpas_version,
                    "namelist": namelist,
                    "ics": str(ics_dir),
                    "ics_md5": _static.md5(str(ics_dir / "ics.json")),
                    "lbcs": None if lbcs_dir is None else str(lbcs_dir),
                    "lbcs_md5": None
                    if lbcs_dir is None
                    else _static.md5(str(lbcs_dir / "lbcs.json")),
                    "ugwp_oro_data": str(orography) if uses["orography"] else None,
                    "geog_dir": None if geog_dir is None else str(geog_dir),
                    "start": ics["start"],
                    "length_hours": length,
                    "history_interval_hours": history_hours,
                    "diagnostics_interval_hours": diagnostics_hours,
                    "time_step": step,
                    # What the streams write beyond MPAS's defaults, so a run made
                    # with other variables is not reused
                    "stream_vars": _forecast.requested_variables(),
                    "history": [str(file) for file in history],
                    "diagnostics": [str(file) for file in diagnostics],
                }
            )
        )
        record_path = run_dir / "forecast.json"
        result = {
            "history": record["history"],
            "diagnostics": record["diagnostics"],
            "run_dir": str(run_dir),
            "record": str(record_path),
        }
        lock = self._install_locks.setdefault(f"init:{run_dir}", asyncio.Lock())
        async with lock:
            self._check_run_dir(run_dir, "forecast.json")
            if not overwrite and self._init_reusable(
                record_path, record, history + diagnostics
            ):
                return {**result, "reused": True}
            self._require_resources("Running a forecast", "service", "compute", "mpi")
            programs = await self.install_mpas(str(mpas_dir))
            if geog_dir is not None:
                await self.install_geog(str(geog_dir), ["ugwp_limb_tau"])
            if _forecast.uses_thompson(namelist):
                await self._ensure_thompson_tables(Path(programs["prefix"]))
            share = Path(programs["prefix"]) / "share" / "MPAS" / "core_atmosphere"
            links = _forecast.tables(str(share))
            # The variables MPAS has, from the Registry of the MPAS installed
            extra = _forecast.stream_variables(
                str(share),
                _variables.read_registry(
                    Path(programs["prefix"]) / _variables.REGISTRY
                ),
            )
            config = {
                "mpas": {
                    "domain": "regional" if mesh["regional"] else "global",
                    "execution": {
                        "executable": programs["atmosphere"],
                        "mpicmd": "$PARSL_MPI_PREFIX",
                    },
                    "length": length,
                    "namelist": {
                        "base_file": str(share / "namelist.atmosphere"),
                        "update_values": namelist,
                    },
                    "streams": _forecast.streams(
                        str(init),
                        history_hours,
                        diagnostics_hours,
                        lbc_hours if mesh["regional"] else None,
                        str(orography) if uses["orography"] else None,
                        str(geog_dir / "ugwp_limb_tau.nc")
                        if geog_dir is not None
                        else None,
                        extra,
                    ),
                }
            }
            if mesh["regional"]:
                # uwtools' MPAS driver links only the boundary files up to the
                # forecast's length. A forecast that ends between two boundary
                # times also needs the one after its end, which the model
                # reads to interpolate to it, so every file is linked here as
                # well. uwtools skips the links that are already there.
                links.update({file.name: str(file) for file in files})
                config["mpas"]["lateral_boundary_conditions"] = {
                    "interval_hours": lbc_hours,
                    # The driver requires an offset but does not use it. The
                    # boundary files are named by valid time, which an offset
                    # of the input data does not change, so 0 is right anyway
                    "offset": 0,
                    "path": str(lbcs_dir),
                }
            config["mpas"]["files_to_link"] = links
            future = self._run_mpas(
                config,
                str(run_dir),
                record,
                executor=["mpi"],
                chiltepin_task_geometry=self._geometry(ranks),
            )
            await self._finished(future, "Running a forecast")
            return {**result, "reused": False}

    @staticmethod
    def _static_reusable(path: Path, wanted: dict[str, Any]) -> dict[str, Any] | None:
        """Return the record of a run that made what ``wanted`` would, and made it all."""
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            return None
        if not isinstance(record, dict):
            return None
        same = ("mpas_version", "geog_dir", "namelist", "grid_md5")
        if any(record.get(key) != wanted[key] for key in same):
            return None
        files = [wanted["static"]]
        if wanted["ugwp_oro_data"] is not None:
            files.append(wanted["ugwp_oro_data"])
        if not all(os.path.isfile(name) for name in files):
            return None
        return record


@chiltepin_agent()
class ModelAgent(_ModelBehavior):
    """Deployable agent that builds MPAS and runs its cores.

    Parameters
    ----------
    mpas_version : str, optional
        The MPAS release to build, by default ``"8.4.2"``
    build_jobs : int, optional
        How many compiles the build runs at once, by default 4
    ranks_per_node : int, optional
        How many MPI ranks of a run go on each node of the ``mpi`` resource, by
        default all of them on one node
    """
