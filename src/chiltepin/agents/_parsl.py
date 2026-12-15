# SPDX-License-Identifier: Apache-2.0
"""Wait for Parsl tasks from agent actions.

Parsl cannot cancel a task: its ``AppFuture.cancel()`` raises
``NotImplementedError``, and the task runs to its end. An action that stopped
waiting for its task when cancelled would release its locks while the task
still writes in its run directory, so ``wait_for_task()`` waits until the task
ends before passing the cancellation on.
"""

import asyncio
import concurrent.futures
import logging
from collections.abc import Iterable
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")


def _name(future: concurrent.futures.Future[Any]) -> str:
    """Return how the log names a task.

    Parameters
    ----------
    future : concurrent.futures.Future
        The task's future

    Returns
    -------
    str
        ``"Parsl task <id>"`` for a Parsl ``AppFuture``, which has the id,
        or ``"a Parsl task"``
    """
    tid = getattr(future, "tid", None)
    return f"Parsl task {tid}" if tid is not None else "a Parsl task"


async def _wait_out(
    future: concurrent.futures.Future[Any], waiting: "asyncio.Future[Any]"
) -> None:
    """Wait for a task to end after a cancellation, and log its error.

    Parameters
    ----------
    future : concurrent.futures.Future
        The task's future
    waiting : asyncio.Future
        The future's one asyncio wrapper, whose error is read here, so asyncio
        does not warn that it was never retrieved
    """
    if not future.done():
        logger.warning(
            f"Cancelled while {_name(future)} runs, which cannot be cancelled, "
            f"so waiting for it to end"
        )
    while not waiting.done():
        try:
            await asyncio.shield(waiting)
        except asyncio.CancelledError:
            continue
        except Exception:
            break
    if not waiting.cancelled() and waiting.exception() is not None:
        error = waiting.exception()
        logger.warning(
            f"{_name(future)} failed after the wait for it was cancelled: "
            f"{type(error).__name__}: {error}"
        )


async def wait_for_task(
    future: concurrent.futures.Future[T],
    also: Iterable[concurrent.futures.Future[Any]] = (),
) -> T:
    """Wait for a Parsl task, and for its end even if the wait is cancelled.

    The task is never cancelled. A cancelled wait goes on until the task, and
    those in ``also``, end, whatever more cancellations come, and then raises
    the cancellation. An error a task ends with after that is logged, since
    the cancellation came first. So an ``asyncio.timeout()`` around the wait
    raises ``TimeoutError`` only once the tasks end.

    Parameters
    ----------
    future : concurrent.futures.Future
        The task's future, such as the ``AppFuture`` a Parsl app returns
    also : iterable of concurrent.futures.Future
        Tasks submitted before the wait that run whether or not it is
        cancelled, such as a build that depends on its download. Only a
        cancelled wait waits for them.

    Returns
    -------
    T
        The task's result

    Raises
    ------
    asyncio.CancelledError
        If the wait is cancelled, once the tasks have ended.
    Exception
        The task's error, if it fails before any cancellation.
    """
    waiting = asyncio.wrap_future(future)
    try:
        return await asyncio.shield(waiting)
    except asyncio.CancelledError:
        await _wait_out(future, waiting)
        # Each once, even if also has the task
        for task in dict.fromkeys(also):
            if task is not future:
                await _wait_out(task, asyncio.wrap_future(task))
        raise
