# SPDX-License-Identifier: Apache-2.0
"""Finding which store has each file, with HTTP HEAD requests, or on disk.

A store that answers 404 or 410 does not have the file. Timeouts, dropped
connections, 429 and 5xx answers are tried again, after a wait that doubles
each time, or as long as the store's Retry-After asks, and reported as errors
if they persist, so a slow or failing store is not taken for one without the
file. Other answers, such as the 403 of a server that blocks a client, are
reported at once. A store that fails for several files in a row is not asked
again. A store with a path has a file if it is there, as a regular file. It
imports only the standard library.
"""

import http.client
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List

# Answers that mean the store does not have the file
MISSING_STATUSES = frozenset((404, 410))
# Answers worth asking again: too many requests, and the server's own errors
RETRY_STATUSES = frozenset((408, 429, 500, 502, 503, 504))
# The longest a store's Retry-After is waited for, in seconds
MAX_RETRY_AFTER = 60.0
# Files in a row a store fails to answer for before it is not asked again
FAILURES_IN_A_ROW = 3


def head(url: str, timeout: float, user_agent: str) -> Dict[str, Any]:
    """Ask a server about one file, once.

    Returns
    -------
    dict
        ``{"size": bytes or None, "etag": the ETag or None}`` if the server
        has it, ``{"missing": status}`` if it does not, or ``{"error": why,
        "retry": bool}`` if the answer says nothing either way, with
        ``"wait"``, the seconds its Retry-After asks for, if it gives them.
    """
    request = urllib.request.Request(
        url, method="HEAD", headers={"User-Agent": user_agent}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            size = response.headers.get("Content-Length")
            return {
                "size": int(size) if size is not None and size.isdigit() else None,
                "etag": response.headers.get("ETag"),
            }
    except urllib.error.HTTPError as e:
        if e.code in MISSING_STATUSES:
            return {"missing": e.code}
        answer = {
            "error": f"HTTP {e.code} {e.reason}",
            "retry": e.code in RETRY_STATUSES,
        }
        after = (e.headers or {}).get("Retry-After")
        if after is not None and after.strip().isdigit():
            answer["wait"] = min(float(after), MAX_RETRY_AFTER)
        return answer
    except (OSError, http.client.HTTPException) as e:
        # URLError and timeouts are OSErrors
        reason = getattr(e, "reason", e)
        return {"error": f"{type(e).__name__}: {reason}", "retry": True}


def on_disk(path: str) -> Dict[str, Any]:
    """Return a file's size if it is a regular file, as ``head()`` answers.

    A path that cannot be read, such as one in a directory without
    permission, is an error, not a file that is missing.
    """
    try:
        status = os.stat(path)
    except FileNotFoundError:
        return {"missing": "not found"}
    except OSError as e:
        return {"error": f"{type(e).__name__}: {e.strerror}", "retry": False}
    if not os.path.isfile(path):
        return {"missing": "not a regular file"}
    return {"size": status.st_size, "etag": None}


def head_with_retries(
    url: str, timeout: float, user_agent: str, attempts: int, wait: float
) -> Dict[str, Any]:
    """Ask a server about one file, again after a wait while it gives no answer.

    The waits double from ``wait``, and are at least what the server's
    Retry-After asks for.
    """
    answer = head(url, timeout, user_agent)
    for attempt in range(1, attempts):
        if "error" not in answer or not answer["retry"]:
            break
        time.sleep(max(wait * 2 ** (attempt - 1), answer.get("wait", 0.0)))
        answer = head(url, timeout, user_agent)
    answer.pop("retry", None)
    answer.pop("wait", None)
    return answer


def find(
    candidates: List[List[Dict[str, str]]],
    timeout: float,
    user_agent: str,
    connections: int,
    attempts: int = 3,
    wait: float = 2.0,
) -> List[Dict[str, Any]]:
    """Find, for each file, the first of its stores that has it.

    ``candidates`` has, for each file, its stores in the order they are tried,
    each as ``{"store": name, "url": url}``, or ``{"store": name,
    "source_path": path}`` for a store on disk. At most ``connections`` requests
    run at once. A store that cannot answer for ``FAILURES_IN_A_ROW`` files in
    a row is not asked about the files after them, so a store that is down
    costs a few files' retries, not every file's.

    Returns
    -------
    list
        For each file, in order, ``{"store", "url" or "source_path", "size",
        "etag"}``
        of the first store that has it, or, if none does, ``{"missing": [stores
        without it], "errors": {store: why}}`` for the stores that could not
        say.
    """
    failures: Dict[str, int] = {}
    lock = threading.Lock()

    def first(options: List[Dict[str, str]]) -> Dict[str, Any]:
        missing: List[str] = []
        errors: Dict[str, str] = {}
        for option in options:
            store = option["store"]
            with lock:
                down = failures.get(store, 0) >= FAILURES_IN_A_ROW
            if down:
                errors[store] = (
                    f"not asked, since {store} could not answer for "
                    f"{FAILURES_IN_A_ROW} files in a row"
                )
                continue
            if "source_path" in option:
                answer = on_disk(option["source_path"])
                answer.pop("retry", None)
            else:
                answer = head_with_retries(
                    option["url"], timeout, user_agent, attempts, wait
                )
            with lock:
                failures[store] = failures.get(store, 0) + 1 if "error" in answer else 0
            if "missing" in answer:
                missing.append(store)
            elif "error" in answer:
                errors[store] = answer["error"]
            else:
                return {**option, **answer}
        return {"missing": missing, "errors": errors}

    if not candidates:
        return []
    workers = max(1, min(connections, len(candidates)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(first, candidates))
