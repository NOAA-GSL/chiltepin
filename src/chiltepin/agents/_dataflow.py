# SPDX-License-Identifier: Apache-2.0
"""Running a run's steps as data flow, through other agents' actions.

Each step of a ``Flow`` is an asyncio task that waits for the steps it needs,
makes its arguments from their results, and calls an action, such as one of
another agent's through its handle. A step starts as soon as the steps it
needs are done, whatever else is running, so independent branches of a run
go on at once. A step whose needed step failed is skipped, the others run to
their end, and ``wait()`` then raises the failure that happened first.

A flow that is cancelled starts no more steps, and stops waiting for the
running ones, but does not cancel their actions: another agent's action may
wait for a Parsl task, which cannot be cancelled, so it runs to its end in its
agent, and a later run can reuse what it made.

Each event, a step waiting, starting, done, failed, skipped or cancelled, is
logged, and recorded in a ``Manifest`` if the flow has one. It knows nothing
of any model or agent.
"""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from chiltepin.agents._manifest import Manifest


class _Skipped(Exception):
    """A step did not run, since a step it needed failed."""


def _retrieve(action: "asyncio.Future[Any]") -> None:
    """Retrieve a step's action's error, which no one may wait for once cancelled.

    Otherwise asyncio logs that it was never retrieved. A later run of the step
    reports it, or reuses what the action made.

    Parameters
    ----------
    action : asyncio.Future
        The step's action's task, which has ended
    """
    if not action.cancelled():
        action.exception()


class Flow:
    """Steps that each run as soon as the steps they need are done.

    Parameters
    ----------
    log : logging.Logger
        Where the events are logged
    manifest : Manifest, optional
        Where the events are recorded too
    """

    def __init__(self, log: logging.Logger, manifest: Manifest | None = None):
        self.log = log
        self.manifest = manifest
        self.tasks: dict[str, "asyncio.Task[Any]"] = {}
        self.failures: list[Exception] = []

    def _record(self, name: str, state: str, **details: Any) -> None:
        """Record a step's new state in the manifest, if the flow has one.

        Parameters
        ----------
        name : str
            The step's name
        state : str
            Its new state, such as ``"running"``
        **details
            What came with it, as ``Manifest.record()`` takes them
        """
        if self.manifest is not None:
            self.manifest.record(name, state, **details)

    def step(
        self,
        name: str,
        action: Callable[..., Awaitable[Any]],
        args: Callable[..., Sequence[Any]],
        needs: Sequence["asyncio.Task[Any]"] = (),
    ) -> "asyncio.Task[Any]":
        """Add a step, which starts once the steps it ``needs`` are done.

        Parameters
        ----------
        name : str
            The step's name, which the log and manifest use
        action : callable
            The coroutine function the step runs, such as an action of another
            agent's handle
        args : callable
            A function that makes ``action``'s arguments from the results of
            the steps in ``needs``. Once those steps are done, it is called with
            one result per step, in the order of ``needs``, and returns a
            sequence, which the step passes to ``action`` as its positional
            arguments. A step that needs nothing gives a function of no
            arguments. For example, a step that needs ``mesh`` can make its
            request from the mesh's result with
            ``lambda mesh: ({"mesh": mesh["grid"]},)``, and ``action`` is then
            called as ``action({"mesh": ...})``.
        needs : sequence of tasks
            The steps whose results the step needs, as ``step()`` returned them

        Returns
        -------
        asyncio.Task
            The step, which later steps can need
        """
        needed = [self._name_of(task) for task in needs]
        if needed:
            self.log.info(f"{name} waiting for {', '.join(needed)}")
        self._record(name, "waiting", needs=needed)

        async def run() -> Any:
            results = []
            for need, task in zip(needed, needs):
                try:
                    results.append(await task)
                except asyncio.CancelledError:
                    self.log.warning(f"{name} cancelled")
                    self._record(name, "cancelled")
                    raise
                except (_Skipped, RuntimeError):
                    self.log.warning(f"{name} skipped, since {need} did not finish")
                    self._record(name, "skipped", error=f"{need} did not finish")
                    raise _Skipped(name) from None
            try:
                arguments = list(args(*results))
                self.log.info(f"{name} started: {json.dumps(arguments, default=str)}")
                self._record(name, "running", arguments=arguments)
                # Shielded, so a cancelled flow stops waiting for the action
                # but does not cancel it
                running = asyncio.create_task(action(*arguments), name=f"action {name}")
                running.add_done_callback(_retrieve)
                result = await asyncio.shield(running)
                reused = isinstance(result, dict) and result.get("reused") is True
                self.log.info(f"{name} done, reused" if reused else f"{name} done")
                self._record(name, "done", result=result)
            except asyncio.CancelledError:
                self.log.warning(
                    f"{name} cancelled; its action, if it started, runs to its end"
                )
                self._record(name, "cancelled")
                raise
            except Exception as e:
                error = f"{type(e).__name__}: {e}"
                self.log.error(f"{name} failed: {error}")
                self._record(name, "failed", error=error)
                failure = RuntimeError(f"The {name} step failed: {error}")
                failure.__cause__ = e
                self.failures.append(failure)
                raise failure
            return result

        task = asyncio.create_task(run(), name=f"step {name}")
        self.tasks[name] = task
        return task

    def _name_of(self, task: "asyncio.Task[Any]") -> str:
        """Return the name of a step's task.

        Parameters
        ----------
        task : asyncio.Task
            The step's task, as ``step()`` returned it

        Returns
        -------
        str
            The step's name

        Raises
        ------
        ValueError
            If the task is not a step of this flow.
        """
        for name, known in self.tasks.items():
            if known is task:
                return name
        raise ValueError("A step needs a task that is not a step of this flow")

    async def cancel(self) -> None:
        """Cancel every step that has not ended, and wait for them to end."""
        for task in self.tasks.values():
            task.cancel()
        await asyncio.gather(*self.tasks.values(), return_exceptions=True)

    async def wait(self) -> dict[str, Any]:
        """Wait for every step to end, and return their results by name.

        If the wait is cancelled, every step is cancelled, and ends, first.

        Raises
        ------
        RuntimeError
            If a step failed, the first to fail, as ``"The <name> step failed:
            ..."``, once every step has ended.
        asyncio.CancelledError
            If the wait, or a step with no failure before it, was cancelled.
        """
        try:
            results = await asyncio.gather(*self.tasks.values(), return_exceptions=True)
        except asyncio.CancelledError:
            await self.cancel()
            raise
        if self.failures:
            raise self.failures[0]
        for result in results:
            if isinstance(result, BaseException) and not isinstance(result, _Skipped):
                raise result
        return dict(zip(self.tasks, results))
