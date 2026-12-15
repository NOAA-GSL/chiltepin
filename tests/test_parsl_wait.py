# SPDX-License-Identifier: Apache-2.0
"""Tests of waiting for Parsl tasks through cancellation."""

import asyncio
import gc
import logging
from concurrent.futures import Future
from unittest.mock import patch

import pytest

from chiltepin.agents._parsl import wait_for_task


async def settle():
    for _ in range(10):
        await asyncio.sleep(0)


async def test_the_task_result_is_returned():
    future = Future()
    future.set_result(42)
    assert await wait_for_task(future) == 42


async def test_the_task_error_is_raised():
    future = Future()
    future.set_exception(OSError("no space"))
    with pytest.raises(OSError, match="no space"):
        await wait_for_task(future)


@pytest.mark.parametrize("cancels", [1, 3])
async def test_a_cancelled_wait_ends_with_the_task(caplog, cancels):
    future = Future()
    waiting = asyncio.create_task(wait_for_task(future))
    await settle()
    with patch.object(future, "cancel") as cancel:
        for _ in range(cancels):
            waiting.cancel()
            await settle()
        # Still waiting, however often it is cancelled, and the task is not
        assert not waiting.done()
        future.set_result(42)
        with pytest.raises(asyncio.CancelledError):
            await waiting
    cancel.assert_not_called()
    assert "so waiting for it to end" in caplog.text


async def test_a_task_failing_after_a_cancel_is_logged(caplog):
    caplog.set_level(logging.WARNING, logger="chiltepin.agents._parsl")
    unretrieved = []
    asyncio.get_running_loop().set_exception_handler(
        lambda loop, context: unretrieved.append(context)
    )

    async def cancel_then_fail():
        future = Future()
        future.tid = 12
        waiting = asyncio.create_task(wait_for_task(future))
        await settle()
        waiting.cancel()
        await settle()
        future.set_exception(OSError("no space"))
        # The cancellation came first, so it is what is raised
        try:
            await waiting
        except asyncio.CancelledError:
            return True
        return False

    # Run apart, so nothing here keeps its futures from being collected
    assert await cancel_then_fail()
    assert "Cancelled while Parsl task 12 runs" in caplog.text
    assert (
        "Parsl task 12 failed after the wait for it was cancelled: OSError: no space"
        in caplog.text
    )
    # Its error was read, so asyncio has none it never retrieved
    await settle()
    gc.collect()
    assert unretrieved == []


async def test_a_cancelled_wait_on_an_ended_task_is_cancelled_at_once(caplog):
    future = Future()
    waiting = asyncio.create_task(wait_for_task(future))
    await settle()
    # The task ends, and the wait is cancelled before it sees the result
    future.set_result(42)
    await asyncio.sleep(0)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    assert "Parsl task" not in caplog.text


async def test_a_timeout_ends_once_the_task_does():
    future = Future()

    async def wait():
        async with asyncio.timeout(0.01):
            return await wait_for_task(future)

    waiting = asyncio.create_task(wait())
    await asyncio.sleep(0.05)
    assert not waiting.done()
    future.set_result(42)
    with pytest.raises(TimeoutError):
        await waiting


async def test_a_task_also_given_is_waited_for_once(caplog):
    caplog.set_level(logging.WARNING, logger="chiltepin.agents._parsl")
    build = Future()
    waiting = asyncio.create_task(wait_for_task(build, also=[build, build]))
    await settle()
    waiting.cancel()
    await settle()
    build.set_result(None)
    with pytest.raises(asyncio.CancelledError):
        await waiting
    assert caplog.text.count("so waiting for it to end") == 1


async def test_a_cancelled_task_ends_the_wait():
    """A future cancelled by its owner, which a Parsl task never is."""
    future = Future()
    waiting = asyncio.create_task(wait_for_task(future))
    await settle()
    future.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting


async def test_a_cancelled_wait_waits_for_the_tasks_submitted_with_it():
    download, build = Future(), Future()
    waiting = asyncio.create_task(wait_for_task(download, also=[build]))
    await settle()
    waiting.cancel()
    download.set_result(None)
    await settle()
    # The build runs once the download ends, so the wait goes on
    assert not waiting.done()
    build.set_result(None)
    with pytest.raises(asyncio.CancelledError):
        await waiting


async def test_the_tasks_submitted_with_it_are_not_waited_for_without_a_cancel():
    download, build = Future(), Future()
    download.set_result(7)
    assert await wait_for_task(download, also=[build]) == 7
    assert not build.done()
