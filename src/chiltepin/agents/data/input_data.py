# SPDX-License-Identifier: Apache-2.0
"""Find and stage the input data of model runs, such as GFS initial conditions."""

import asyncio
import datetime as dt
import logging
from typing import Any, Dict, List, Optional

import parsl
from parsl.errors import NoDataFlowKernelError

import chiltepin
from chiltepin.agents import agent_action, chiltepin_agent
from chiltepin.agents.data import _catalog, _http, _request
from chiltepin.tasks import python_task

logger = logging.getLogger(__name__)

PROJECT_URL = "https://github.com/NOAA-GSL/chiltepin"


class _InputDataBehavior:
    """Input data behavior: requests for a run's data, and where its files are.

    ``resolve_input_data()`` checks a request against the catalog of sources,
    lists the files of every cycle, with where each is staged, and finds which
    store has each one, on the ``service`` resource.
    """

    def __init__(self, connections: int = 4, timeout_seconds: float = 60.0):
        """Initialize the input data behavior.

        Parameters
        ----------
        connections : int, optional
            Most requests to stores at once, by default 4
        timeout_seconds : float, optional
            How long to wait for a store to answer, by default 60 seconds.
            A request that times out is tried twice more.

        Raises
        ------
        ValueError
            If ``connections`` is not a whole number from 1 to 32, or
            ``timeout_seconds`` is not a positive number.
        """
        if (
            isinstance(connections, bool)
            or not isinstance(connections, int)
            or not 1 <= connections <= 32
        ):
            raise ValueError(
                f"connections must be a whole number from 1 to 32, got {connections!r}"
            )
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not timeout_seconds > 0
        ):
            raise ValueError(
                f"timeout_seconds must be a positive number, got {timeout_seconds!r}"
            )
        self.connections = connections
        self.timeout_seconds = float(timeout_seconds)
        self.catalog = _catalog.load()
        # Stores are told who is asking, as their usage policies ask
        self.user_agent = f"chiltepin/{chiltepin.__version__} (+{PROJECT_URL})"

    @staticmethod
    def _now() -> dt.datetime:
        """Return the current UTC time, which tests may set."""
        return dt.datetime.now(dt.timezone.utc)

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

    @python_task
    def _find_files(
        self,
        candidates: List[List[Dict[str, str]]],
        timeout: float,
        user_agent: str,
        connections: int,
    ) -> List[Dict[str, Any]]:
        """Find which store has each file, on ``service``, as ``_http.find()`` does."""
        return _http.find(candidates, timeout, user_agent, connections)

    @agent_action
    async def resolve_input_data(
        self, request: Dict[str, Any], check: bool = True
    ) -> Dict[str, Any]:
        """Return the files a request for a run's input data needs, without fetching them.

        Parameters
        ----------
        request : dict
            What data to find:

            * ``source``: the model the data comes from, by default ``"GFS"``
            * ``grid``: the source's grid, such as ``"1p00"``, by default the
              source's finest
            * ``yyyymmddhh``: the run's initialization time, such as
              ``"2024060112"``, or for several runs, ``first_cycle``,
              ``last_cycle`` and ``cycle_frequency_hours``
            * ``ics_or_lbcs``: ``"ics"``, ``"lbcs"`` or ``"both"``, required
            * ``forecast_length``: the run's length in hours, needed for
              boundary conditions
            * ``lbc_interval_hours``: hours between boundary conditions, needed
              for them. The first is one interval after the start.
            * ``time_offset_hours``: how many hours before the run's
              initialization the source's cycle is, by default 0
            * ``output_path``: the directory the data is staged under, in
              ``<yyyymmddhh>/ics`` and ``<yyyymmddhh>/lbcs``
            * ``stores``: the stores to try, in order, by default all the
              source's, in the catalog's order
        check : bool, optional
            Whether to ask the stores which of them has each file, on the
            ``service`` resource, by default True. Without it, only the
            candidate URLs are listed.

        Returns
        -------
        dict
            The request as checked, with its defaults, and ``cycles``, for each
            run its ``cycle``, the ``source_cycle`` its files come from, the
            stores ``skipped`` and why, and its ``files``. Each file has its
            ``role``, ``forecast_hour``, ``valid_time``, ``name``, the ``path``
            it is staged at, and its ``candidates``, the ``store`` and ``url``
            of each store that may have it. With ``check``, each file also has
            the ``store``, ``url``, ``size`` and ``etag`` of the first store
            that has it, or ``missing``, the stores without it, and
            ``errors``, the stores that could not say, and the result has
            ``files``, the number of files, ``bytes``, their total size,
            ``unavailable``, the files no store was found to have, and
            ``complete``, whether every file was found.

        Raises
        ------
        ValueError
            If the request is invalid, or does not fit its source, such as a
            forecast hour its grid does not have or a cycle that has not run.
        RuntimeError
            If ``check`` is set and the ``service`` resource is not defined,
            or the stores cannot be asked.
        """
        if not isinstance(check, bool):
            raise ValueError(f"check must be True or False, got {check!r}")
        result = _request.plan(request, self.catalog, self._now())
        if not check:
            return result
        self._require_resources("Checking the stores", "service")
        files = [file for cycle in result["cycles"] for file in cycle["files"]]
        future = self._find_files(
            [file["candidates"] for file in files],
            self.timeout_seconds,
            self.user_agent,
            self.connections,
            executor=["service"],
        )
        try:
            found = await asyncio.wrap_future(future)
        except Exception as e:
            raise RuntimeError(f"Asking the stores for the files failed: {e}") from e
        unavailable = []
        for file, answer in zip(files, found):
            file.update(answer)
            if "missing" in answer:
                unavailable.append(
                    {
                        "path": file["path"],
                        "missing": answer["missing"],
                        "errors": answer["errors"],
                    }
                )
        result.update(
            files=len(files),
            bytes=sum(file.get("size") or 0 for file in files),
            unavailable=unavailable,
            complete=not unavailable,
        )
        return result


@chiltepin_agent()
class InputDataAgent(_InputDataBehavior):
    """Deployable agent that finds and stages the input data of model runs.

    It knows the sources in its catalog, starting with GFS, and the stores
    that have their files, such as NOAA's data on Amazon Web Services and
    NCEP's NOMADS server.

    Parameters
    ----------
    connections : int, optional
        Most requests to stores at once, by default 4
    timeout_seconds : float, optional
        How long to wait for a store to answer, by default 60 seconds
    """
