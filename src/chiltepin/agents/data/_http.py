# SPDX-License-Identifier: Apache-2.0
"""Finding which store has each file, with HTTP HEAD requests.

A store that answers 404, 403 or 410 does not have the file. Timeouts,
dropped connections, 429 and 5xx answers are tried again, after a wait that
doubles each time, and reported as errors if they persist, so a slow or
failing store is not taken for one without the file. It imports only the
standard library.
"""

import http.client
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List

# Answers that mean the store does not have the file
MISSING_STATUSES = frozenset((403, 404, 410))
# Answers worth asking again: too many requests, and the server's own errors
RETRY_STATUSES = frozenset((408, 429, 500, 502, 503, 504))


def head(url: str, timeout: float, user_agent: str) -> Dict[str, Any]:
    """Ask a server about one file, once.

    Returns
    -------
    dict
        ``{"size": bytes or None, "etag": the ETag or None}`` if the server
        has it, ``{"missing": status}`` if it does not, or ``{"error": why,
        "retry": bool}`` if the answer says nothing either way.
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
        return {"error": f"HTTP {e.code} {e.reason}", "retry": e.code in RETRY_STATUSES}
    except (OSError, http.client.HTTPException) as e:
        # URLError and timeouts are OSErrors
        reason = getattr(e, "reason", e)
        return {"error": f"{type(e).__name__}: {reason}", "retry": True}


def head_with_retries(
    url: str, timeout: float, user_agent: str, attempts: int, wait: float
) -> Dict[str, Any]:
    """Ask a server about one file, again after a wait while it gives no answer."""
    answer = head(url, timeout, user_agent)
    for attempt in range(1, attempts):
        if "error" not in answer or not answer["retry"]:
            break
        time.sleep(wait * 2 ** (attempt - 1))
        answer = head(url, timeout, user_agent)
    answer.pop("retry", None)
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
    each as ``{"store": name, "url": url}``. At most ``connections`` requests
    run at once.

    Returns
    -------
    list
        For each file, in order, ``{"store", "url", "size", "etag"}`` of the
        first store that has it, or, if none does, ``{"missing": [stores
        without it], "errors": {store: why}}`` for the stores that could not
        say.
    """

    def first(options: List[Dict[str, str]]) -> Dict[str, Any]:
        missing: List[str] = []
        errors: Dict[str, str] = {}
        for option in options:
            answer = head_with_retries(
                option["url"], timeout, user_agent, attempts, wait
            )
            if "missing" in answer:
                missing.append(option["store"])
            elif "error" in answer:
                errors[option["store"]] = answer["error"]
            else:
                return {**option, **answer}
        return {"missing": missing, "errors": errors}

    if not candidates:
        return []
    with ThreadPoolExecutor(
        max_workers=max(1, min(connections, len(candidates)))
    ) as pool:
        return list(pool.map(first, candidates))
