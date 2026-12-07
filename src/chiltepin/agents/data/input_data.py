# SPDX-License-Identifier: Apache-2.0
"""Find and stage the input data of model runs, from GFS, HRRR or RAP."""

import asyncio
import datetime as dt
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import parsl
from parsl.errors import NoDataFlowKernelError

import chiltepin
from chiltepin.agents import agent_action, chiltepin_agent
from chiltepin.agents.data import _answer, _catalog, _http, _request, _stage
from chiltepin.tasks import python_task

logger = logging.getLogger(__name__)


class _MissingLength(ValueError):
    """A request for boundary conditions whose prompt does not say its length."""


PROJECT_URL = "https://github.com/NOAA-GSL/chiltepin"
# The longest prompt read, in characters
MAX_PROMPT = 4000
# The keys a request with a prompt has besides the request's own
PROMPT_KEYS = ("prompt", "model", "reasoning_effort")
# What the model is checked with, before a request with a prompt has its own
# output_path
_PLACEHOLDER_PATH = "/input-data"


class _InputDataBehavior:
    """Input data behavior: requests for a run's data, and staging its files.

    ``resolve_input_data()`` checks a request against the catalog of sources,
    lists the files of every cycle, with where each is staged, and finds which
    store has each one, on the ``service`` resource. ``fetch_input_data()``
    also stages them there.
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

    @python_task
    def _read_prompt(
        self,
        prompt: str,
        model: str,
        reasoning_effort: Optional[str],
        correction: Optional[List[Any]] = None,
    ) -> Dict[str, Any]:
        """Read a prompt with the model, on ``service``, as ``_prompt.read()`` does.

        Returns ``{"answer": ...}``, or ``{"error": ...}``, since the exception
        does not cross the executor as it is raised, with ``"missing": True``
        if the ``llm`` extra is not installed there.
        """
        try:
            from chiltepin.agents.data import _prompt
        except ImportError as e:
            return {
                "error": f"{e}. Install chiltepin[llm] in the environment of the "
                "service resource",
                "missing": True,
            }
        earlier = None if correction is None else (correction[0], correction[1])
        try:
            return {"answer": _prompt.read(prompt, model, reasoning_effort, earlier)}
        except RuntimeError as e:
            return {"error": str(e)}

    async def _ask_model(
        self,
        prompt: str,
        model: str,
        reasoning_effort: Optional[str],
        correction: Optional[List[Any]] = None,
    ) -> Dict[str, Any]:
        """Return the model's answer to a prompt, read on ``service``.

        Raises
        ------
        RuntimeError
            If the task cannot run, the ``llm`` extra is missing, or the model
            cannot be reached or gives no valid answer.
        """
        future = self._read_prompt(
            prompt, model, reasoning_effort, correction, executor=["service"]
        )
        try:
            read = await asyncio.wrap_future(future)
        except Exception as e:
            raise RuntimeError(f"Reading the prompt failed: {e}") from e
        if "error" in read:
            raise RuntimeError(f"Reading the prompt failed: {read['error']}")
        return read["answer"]

    async def _request_from_prompt(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Return the request a request with a prompt makes, planned.

        The model reads the prompt, the request is made from its answer, with
        the caller's keys, and planned as any request is. If it cannot be, the
        model is told why and asked once more.

        Returns
        -------
        dict
            ``{"request": the request made, "defaults": the defaults it took,
            by key, with why, "plan": its plan}``, and ``corrected``, why the
            model's first answer could not be used, if it was asked again

        Raises
        ------
        ValueError
            If the prompt, model or reasoning effort is invalid, or the
            request the model's answers make cannot be made.
        RuntimeError
            If the ``service`` resource is not defined, or the model cannot be
            read, as ``_ask_model()`` raises.
        """
        prompt = request.get("prompt")
        model = request.get("model")
        effort = request.get("reasoning_effort")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if len(prompt) > MAX_PROMPT:
            raise ValueError(
                f"prompt has {len(prompt)} characters, more than the {MAX_PROMPT} "
                "one may have"
            )
        if not isinstance(model, str) or not model.strip():
            raise ValueError(
                "A request with a prompt needs model, a litellm model string such "
                "as 'bedrock/us.anthropic.claude-sonnet-5-5'"
            )
        if effort is not None and (not isinstance(effort, str) or not effort.strip()):
            raise ValueError(f"reasoning_effort must be a string, got {effort!r}")
        given = {key: value for key, value in request.items() if key not in PROMPT_KEYS}
        unknown = sorted(str(key) for key in given if key not in _request.REQUEST_KEYS)
        if unknown:
            raise ValueError(
                f"Unknown request keys: {', '.join(unknown)}. A request with a "
                f"prompt has {', '.join(PROMPT_KEYS)} and the request's keys"
            )
        # A request made only to be read has no output_path, which is needed
        # to plan it
        planned = {"output_path": _PLACEHOLDER_PATH, **given}
        self._require_resources("Reading a prompt", "service")
        now = self._now()
        answer = await self._ask_model(prompt, model, effort)
        corrected = None
        try:
            made, defaults, plan = self._made(answer, planned, now)
        except _MissingLength:
            raise
        except ValueError as e:
            reason = str(e)
            answer = await self._ask_model(prompt, model, effort, [answer, reason])
            try:
                made, defaults, plan = self._made(answer, planned, now)
            except ValueError as again:
                last = (
                    str(again)
                    .removeprefix("The prompt cannot be made into a request: ")
                    .rstrip(".")
                )
                first = (
                    "" if last == reason.rstrip(".") else f" The first answer: {reason}"
                )
                raise ValueError(
                    f"The prompt cannot be made into a request: {last}.{first}"
                ) from None
            corrected = reason
        if "output_path" not in given:
            del made["output_path"]
        result = {"request": made, "defaults": defaults, "plan": plan}
        if corrected is not None:
            result["corrected"] = corrected
        return result

    def _made(
        self, answer: Dict[str, Any], given: Dict[str, Any], now: dt.datetime
    ) -> tuple:
        """Return the request a model's answer makes, its defaults, and its plan.

        A request for boundary conditions without a forecast length is refused
        here, with what to say, and not told to the model, which would make
        one up.

        Raises
        ------
        ValueError
            If the answer makes no request that can be made.
        """
        made, defaults = _answer.request_of(answer, given, now)
        lbcs = str(made.get("ics_or_lbcs", "")).strip().lower() in ("both", "lbcs")
        if lbcs and "forecast_length" not in made:
            raise _MissingLength(
                "The prompt cannot be made into a request: it does not say how "
                "long the forecast is, which its "
                "boundary conditions need. Say how long, such as '48 hour "
                "forecast', or that the run is global, for initial conditions only"
            )
        return made, defaults, _request.plan(made, self.catalog, now)

    @agent_action
    async def input_data_request_from_prompt(
        self, prompt: str, model: str, reasoning_effort: Optional[str] = None
    ) -> Dict[str, Any]:
        """Return the request for a run's input data a prompt describes.

        An LLM reads the prompt on the ``service`` resource, such as "data to
        initialize a 48 hour limited-area forecast at 12Z yesterday", and says
        what it asks for and when, in words: a date, a number of days from
        today or a weekday, an hour and a time zone. The agent works out the
        times, from its current time, and checks the request as
        ``resolve_input_data()`` does. A request that cannot be made is told
        to the model, which is asked once more.

        Parameters
        ----------
        prompt : str
            What data a run needs, at most 4000 characters
        model : str
            The litellm model string, such as
            ``"bedrock/us.anthropic.claude-sonnet-5-5"``. The model's
            credentials must be in the environment of the ``service``
            resource.
        reasoning_effort : str, optional
            How much the model reasons before answering, passed to litellm,
            such as ``"none"`` to turn reasoning off for Ollama's Qwen models.
            By default the model's own setting is used.

        Returns
        -------
        dict
            ``{"request": the request, without output_path, which
            resolve_input_data() and fetch_input_data() take once it has one,
            "defaults": what the prompt did not say and was given, by key,
            with why}``, and ``corrected``, why the model's first answer could
            not be used, if it was asked again

        Raises
        ------
        ValueError
            If an argument is invalid, or the model's answers make no request
            that can be made, such as for a cycle that has not run.
        RuntimeError
            If the ``service`` resource is not defined, the ``llm`` extra is
            not installed there, or the model cannot be reached or gives no
            valid answer.
        """
        made = await self._request_from_prompt(
            {"prompt": prompt, "model": model, "reasoning_effort": reasoning_effort}
        )
        return {key: value for key, value in made.items() if key != "plan"}

    async def _planned(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Return a request's plan, reading its prompt first if it has one.

        A plan from a prompt also has the ``request`` it made and its
        ``defaults``.
        """
        if isinstance(request, dict) and "prompt" in request:
            # Checked before the model is asked, since the model is checked
            # with a placeholder in its place
            if "output_path" not in request:
                raise ValueError(
                    "The request needs output_path, the directory to stage the "
                    "data in, with its prompt"
                )
            made = await self._request_from_prompt(request)
            return {
                **made["plan"],
                **{key: value for key, value in made.items() if key != "plan"},
            }
        return _request.plan(request, self.catalog, self._now())

    @python_task
    def _stage_files(
        self,
        cycles: List[Dict[str, Any]],
        header: Dict[str, Any],
        overwrite: bool,
        timeout: float,
        user_agent: str,
        connections: int,
    ) -> List[Dict[str, Any]]:
        """Stage every run's files, on ``service``, as ``_stage.stage()`` does."""
        return _stage.stage(cycles, header, overwrite, timeout, user_agent, connections)

    async def _ask_stores(self, result: Dict[str, Any]) -> None:
        """Ask the stores which has each file of a plan, on ``service``.

        Each file gets the answer of ``_http.find()``, and ``result`` gets
        ``files``, ``bytes``, ``unavailable`` and ``complete``.

        Raises
        ------
        RuntimeError
            If the task cannot run.
        """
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

    @agent_action
    async def resolve_input_data(
        self, request: Dict[str, Any], check: bool = True
    ) -> Dict[str, Any]:
        """Return the files a request for a run's input data needs, without fetching them.

        Parameters
        ----------
        request : dict
            What data to find:

            * ``source``: the model the data comes from, ``"GFS"``,
              ``"HRRR"`` or ``"RAP"``, by default ``"GFS"``
            * ``grid``: the source's grid or product, such as ``"1p00"`` or
              ``"wrfprs"``, by default the catalog's for the source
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
              source's, in the catalog's order. Each is the name of one of
              the catalog's, or a store of your own: a dict with a ``url``,
              starting with ``http://`` or ``https://``, or an absolute
              ``path``, of the directory of a cycle's files, as a template,
              and optionally its ``name`` and ``file_names``, templates of
              the names of a forecast hour's files, by default the
              catalog's.

            Or it has a ``prompt``, its ``model`` and optionally its
            ``reasoning_effort``, as ``input_data_request_from_prompt()``
            reads them, with ``output_path`` and any of the keys above, which
            replace what the model reads.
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
            ``role``, ``forecast_hour``, ``valid_time``, ``name``, ``format``,
            the ``path`` it is staged at, and its ``candidates``, the
            ``store`` and the ``url``, or ``source_path`` on disk, of each
            store that may have it. With ``check``, each file also has the
            ``store``, ``url`` or ``source_path``, ``size`` and ``etag`` of
            the first store that has it, or ``missing``, the stores without
            it, and
            ``errors``, the stores that could not say, and the result has
            ``files``, the number of files, ``bytes``, their total size,
            ``unavailable``, the files no store was found to have, and
            ``complete``, whether every file was found. A request with a
            prompt also has ``request``, the request it was made into, and
            ``defaults``, as ``input_data_request_from_prompt()`` returns them.

        Raises
        ------
        ValueError
            If the request is invalid, or does not fit its source, such as a
            forecast hour its grid does not have at a cycle, or a cycle that
            has not run.
        RuntimeError
            If ``check`` is set and the ``service`` resource is not defined,
            or the stores cannot be asked.
        """
        if not isinstance(check, bool):
            raise ValueError(f"check must be True or False, got {check!r}")
        result = await self._planned(request)
        if not check:
            return result
        self._require_resources("Checking the stores", "service")
        await self._ask_stores(result)
        return result

    @agent_action
    async def fetch_input_data(
        self,
        request: Dict[str, Any],
        overwrite: bool = False,
        allow_incomplete: bool = False,
    ) -> Dict[str, Any]:
        """Stage the files a request for a run's input data needs.

        The request is resolved as ``resolve_input_data()`` resolves it, and
        each file is downloaded, or copied from a store on disk, on the
        ``service`` resource, into its path. A file is written beside its path
        and renamed into it once it is complete and checked: its size is the
        store's, its MD5 is the one an AWS ETag gives, and a GRIB2 file starts
        with ``GRIB`` and ends with ``7777``. A download that is cut off is
        resumed. A file that fails at one store is taken from the next that
        has it. Each run's directory gets an ``input_data.json``, written last,
        that lists its files.

        Parameters
        ----------
        request : dict
            What data to stage, as for ``resolve_input_data()``
        overwrite : bool, optional
            Whether to stage files again that are already staged, by default
            False. Without it, a staged file of its store's size, or of the
            size its run's manifest records if no store has it now, that
            passes its format's check is kept.
        allow_incomplete : bool, optional
            Whether to return when some files cannot be staged, by default
            False, which raises after staging the others.

        Returns
        -------
        dict
            As ``resolve_input_data()`` returns, with, for each file, its
            ``status``, ``"downloaded"``, ``"copied"``, ``"reused"`` or
            ``"failed"``, its ``store``, ``url`` or ``source_path``, ``size``
            and ``md5``, the MD5 checked, or None, or, if it failed, its
            ``errors``, by store. Each run has its ``manifest``, the path of
            its ``input_data.json``. The result has ``downloaded``, ``copied``
            and ``reused``, how many files were, ``bytes_staged``, the bytes
            downloaded or copied now, ``unavailable``, the ``path`` and
            ``errors`` of each file that failed, and ``complete``.

        Raises
        ------
        ValueError
            If the request is invalid, as for ``resolve_input_data()``, or
            ``overwrite`` or ``allow_incomplete`` is not True or False.
        RuntimeError
            If the ``service`` resource is not defined, a task cannot run, or
            without ``allow_incomplete``, a file cannot be staged. The files
            that could be are staged then, and listed in the manifests.
        """
        for name, value in (
            ("overwrite", overwrite),
            ("allow_incomplete", allow_incomplete),
        ):
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be True or False, got {value!r}")
        result = await self._planned(request)
        self._require_resources("Fetching input data", "service")
        await self._ask_stores(result)
        header = {
            key: value
            for key, value in result.items()
            if key
            not in (
                "cycles",
                "files",
                "bytes",
                "unavailable",
                "complete",
                "request",
                "defaults",
                "corrected",
            )
        }
        future = self._stage_files(
            result["cycles"],
            header,
            overwrite,
            self.timeout_seconds,
            self.user_agent,
            self.connections,
            executor=["service"],
        )
        try:
            staged = await asyncio.wrap_future(future)
        except Exception as e:
            raise RuntimeError(f"Staging the files failed: {e}") from e

        counts = {"downloaded": 0, "copied": 0, "reused": 0, "failed": 0}
        unavailable = []
        total = 0
        for cycle, run in zip(result["cycles"], staged):
            cycle["manifest"] = run["manifest"]
            for file, answer in zip(cycle["files"], run["files"]):
                # What the stores were found to have is replaced by what was
                # staged, from where
                for key in ("store", "url", "source_path", "etag", "missing", "errors"):
                    file.pop(key, None)
                total += answer.pop("bytes")
                file.update(answer)
                counts[answer["status"]] += 1
                if answer["status"] == "failed":
                    unavailable.append(
                        {"path": file["path"], "errors": answer["errors"]}
                    )
        result.update(
            downloaded=counts["downloaded"],
            copied=counts["copied"],
            reused=counts["reused"],
            bytes_staged=total,
            unavailable=unavailable,
            complete=not unavailable,
        )
        if unavailable and not allow_incomplete:
            shown = "; ".join(
                f"{Path(file['path']).name}: "
                + ", ".join(f"{store}: {why}" for store, why in file["errors"].items())
                for file in unavailable[:3]
            )
            more = f", and {len(unavailable) - 3} more" if len(unavailable) > 3 else ""
            failing = [
                cycle["manifest"]
                for cycle in result["cycles"]
                if any(file["status"] == "failed" for file in cycle["files"])
            ]
            manifests = ", ".join(failing[:3]) + (", ..." if len(failing) > 3 else "")
            raise RuntimeError(
                f"{len(unavailable)} of {result['files']} files could not be staged "
                f"({shown}{more}). The others are staged, and the manifests list "
                f"them all: {manifests}. Ask again to stage only what is missing."
            )
        return result


@chiltepin_agent()
class InputDataAgent(_InputDataBehavior):
    """Deployable agent that finds and stages the input data of model runs.

    It knows the sources in its catalog, GFS, HRRR and RAP, and the stores
    that have their files, such as NOAA's data on Amazon Web Services and
    NCEP's NOMADS server, and takes stores of its callers' own, by URL or
    path.

    Parameters
    ----------
    connections : int, optional
        Most requests to stores at once, by default 4
    timeout_seconds : float, optional
        How long to wait for a store to answer, by default 60 seconds
    """
