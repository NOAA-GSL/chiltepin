# SPDX-License-Identifier: Apache-2.0
"""Build MPAS-Atmosphere, and run its init_atmosphere and atmosphere cores."""

import asyncio
import logging
import os
import re
import shlex
import textwrap
from pathlib import Path
from typing import Any, Dict, Optional

import parsl
from parsl.app.errors import BashExitFailure
from parsl.errors import NoDataFlowKernelError

from chiltepin.agents import agent_action, chiltepin_agent
from chiltepin.tasks import bash_task

logger = logging.getLogger(__name__)

# The MPAS release built by default, the latest when this was written
MPAS_VERSION = "8.4.2"
_VERSION_RE = re.compile(r"(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*)){1,2}")


class _ModelBehavior:
    """MPAS model behavior: building MPAS, and running its cores.

    ``install_mpas()`` builds MPAS-Atmosphere's ``init_atmosphere`` and
    ``atmosphere`` cores with MPAS's CMake build, in a directory of an
    experiment's own.
    """

    # The SHA-256 of the source tarball of each release this agent checks,
    # which GitHub lists in the release's notes
    _SOURCE_SHA256 = {
        "8.4.2": "03e2d518c2f32eccbfa84a48d2c7efa223967819f4f72856f36b87c3b1a796f5",
    }

    def __init__(self, mpas_version: str = MPAS_VERSION, build_jobs: int = 4):
        """Initialize the MPAS model behavior.

        Parameters
        ----------
        mpas_version : str, optional
            The MPAS release to build, by default the latest when this was
            written, ``"8.4.2"``
        build_jobs : int, optional
            How many compiles the build runs at once, by default 4

        Raises
        ------
        ValueError
            If ``mpas_version`` is not a release number from 8.0 on, such as
            ``"8.4.2"``, or ``build_jobs`` is not a whole number from 1 to 64.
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
        self.mpas_version = mpas_version
        self.build_jobs = build_jobs
        # Serializes the builds of each MPAS directory
        self._install_locks: Dict[str, asyncio.Lock] = {}

    def __getstate__(self) -> Dict[str, Any]:
        """Return picklable state for task submission.

        Task methods send ``self`` to workers. A lock with waiting requests cannot
        be pickled, and workers do not need the locks.
        """
        state = self.__dict__.copy()
        del state["_install_locks"]
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        """Restore state on a worker, with no locks."""
        self.__dict__.update(state)
        self._install_locks = {}

    # Resources

    @staticmethod
    def _configured_resources() -> Optional[set]:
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
    def _executables(prefix: Path) -> Optional[Dict[str, str]]:
        """Return a finished install's prefix and programs, or None if it lacks any."""
        if not (prefix / ".installed").is_file():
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

    @agent_action
    async def install_mpas(self, mpas_dir: str) -> Dict[str, str]:
        """Download and build MPAS in a directory, unless it is built there.

        The MPAS release, the MPAS-Data tables and the physics repositories it
        needs are downloaded on the ``service`` resource, and MPAS is built on
        the ``compute`` resource, in ``mpas_dir/<version>``, with MPAS's CMake
        build. Both cores are built: ``init_atmosphere``, which makes a mesh's
        static fields and a run's initial and boundary conditions, and
        ``atmosphere``, the model. An experiment's own MPAS directory, such as
        ``Experiment.tools / "mpas"``, keeps the experiment self-contained.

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
            for stage, future in (("download", download), ("build", build)):
                try:
                    await asyncio.wrap_future(future)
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


@chiltepin_agent()
class ModelAgent(_ModelBehavior):
    """Deployable agent that builds MPAS and runs its cores.

    Parameters
    ----------
    mpas_version : str, optional
        The MPAS release to build, by default ``"8.4.2"``
    build_jobs : int, optional
        How many compiles the build runs at once, by default 4
    """
