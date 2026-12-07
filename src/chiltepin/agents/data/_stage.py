# SPDX-License-Identifier: Apache-2.0
"""Staging a request's files: each downloaded or copied, checked, into its place.

A file is written to ``<path>.part`` and renamed to its path only when it is
complete and checked: its size is the store's, its MD5 is the one the store's
ETag gives, if it gives one, and a GRIB2 file starts with ``GRIB`` and ends
with ``7777``. A download that is cut off is resumed from where it stopped, with
an HTTP range request. A file already staged, of the size its store gives or
its run's manifest records, is kept. Each run's directory gets a
``input_data.json`` of its files, written last. It imports only the standard
library and chiltepin's own modules.
"""

import hashlib
import http.client
import json
import os
import re
import shutil
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from chiltepin.agents.data import _http

PART = ".part"
MANIFEST = "input_data.json"
# How much of a file is read or written at once
CHUNK = 1 << 20
# The most times a download is tried, however much each gets of it
MAX_ATTEMPTS = 50
_MD5 = re.compile(r"[0-9a-f]{32}")


def etag_md5(etag: Optional[str]) -> Optional[str]:
    """Return the MD5 an ETag is, or None if it is not one.

    S3 gives a file's MD5, in quotes, as its ETag, unless the file was uploaded
    in parts, when the ETag has a ``-`` and the number of parts.
    """
    if not etag:
        return None
    value = etag.strip().removeprefix("W/").strip('"').lower()
    return value if _MD5.fullmatch(value) else None


def md5_of(path: str) -> str:
    """Return the MD5 of a file, as hex."""
    digest = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def format_problem(path: str, file_format: Optional[str]) -> Optional[str]:
    """Return what is wrong with a file of a format, or None if nothing is.

    A GRIB2 file's messages each start with ``GRIB`` and end with ``7777``, so
    the file does, unless it is cut off or is not GRIB at all, such as an
    error page. Other formats are not checked.
    """
    if file_format != "grib2":
        return None
    size = os.path.getsize(path)
    if size < 8:
        return f"it has {size} bytes, too few for GRIB2"
    with open(path, "rb") as stream:
        start = stream.read(4)
        stream.seek(-4, os.SEEK_END)
        end = stream.read(4)
    if start != b"GRIB":
        return "it does not start with GRIB, so it is not GRIB2"
    if end != b"7777":
        return "it does not end with 7777, so it is cut off"
    return None


def problem(
    path: str, size: Optional[int], md5: Optional[str], file_format: Optional[str]
) -> Optional[str]:
    """Return what is wrong with a file staged or copied, or None if nothing is."""
    actual = os.path.getsize(path)
    if size is not None and actual != size:
        return f"it has {actual} bytes, not the store's {size}"
    wrong = format_problem(path, file_format)
    if wrong is not None:
        return wrong
    if md5 is not None and md5_of(path) != md5:
        return "its MD5 is not the one the store gives"
    return None


def download_once(
    url: str, part: str, size: Optional[int], timeout: float, user_agent: str
) -> Dict:
    """Download a file to ``part`` once, resuming what ``part`` already has.

    A part of the file's ``size`` is complete, so nothing is asked for. One
    longer than it is not the file's, and is started again.

    Returns
    -------
    dict
        ``{"bytes": the bytes written}`` once the server has sent the rest of
        the file, ``{"missing": status}`` if it does not have it, or
        ``{"error": why, "retry": bool, "bytes": the bytes written}``, each
        with ``"resumed"``, whether a part was resumed with a range request.
    """
    have = os.path.getsize(part) if os.path.exists(part) else 0
    if size is not None and have > size:
        os.remove(part)
        have = 0
    if size is not None and have == size:
        return {"bytes": 0, "resumed": False}
    answer = _get(url, part, have, timeout, user_agent)
    answer["resumed"] = bool(have)
    return answer


def _get(url: str, part: str, have: int, timeout: float, user_agent: str) -> Dict:
    """Ask for a file, from byte ``have`` on, and write it to ``part``."""
    headers = {"User-Agent": user_agent}
    if have:
        headers["Range"] = f"bytes={have}-"
    request = urllib.request.Request(url, headers=headers)
    written = 0
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            # A server that ignores the range sends the whole file again
            mode = "ab" if have and response.status == 206 else "wb"
            length = response.headers.get("Content-Length")
            with open(part, mode) as stream:
                for chunk in iter(lambda: response.read(CHUNK), b""):
                    stream.write(chunk)
                    written += len(chunk)
        # http.client ends a read cut off before its Content-Length without
        # an error, so the bytes are counted
        if length is not None and length.isdigit() and written < int(length):
            return {
                "error": f"the transfer was cut off after {written} of {length} bytes",
                "retry": True,
                "bytes": written,
            }
        return {"bytes": written}
    except urllib.error.HTTPError as e:
        if e.code == 416:
            # The part holds the whole file, or more than it, and the store
            # gave no size to tell which: start again
            os.remove(part)
            return {"error": "HTTP 416 the range asked for", "retry": True, "bytes": 0}
        if e.code in _http.MISSING_STATUSES:
            return {"missing": e.code}
        return {
            "error": f"HTTP {e.code} {e.reason}",
            "retry": e.code in _http.RETRY_STATUSES,
            "bytes": written,
        }
    except (OSError, http.client.HTTPException) as e:
        # Timeouts, dropped connections and transfers cut off. What was
        # written is kept, and the next attempt resumes from it.
        reason = getattr(e, "reason", e)
        return {
            "error": f"{type(e).__name__}: {reason}",
            "retry": True,
            "bytes": written,
        }


def download(
    url: str,
    part: str,
    size: Optional[int],
    md5: Optional[str],
    file_format: Optional[str],
    timeout: float,
    user_agent: str,
    attempts: int,
    wait: float,
) -> Dict[str, Any]:
    """Download a file to ``part``, resuming and trying again, and check it.

    A download is tried again while it may succeed, up to ``attempts`` times
    in a row without getting any more of the file, so a slow link that is cut
    off often but makes progress each time finishes. It is tried at most
    ``MAX_ATTEMPTS`` times in all. A file that is complete but fails its
    checks after it was resumed is downloaded again from the start, once,
    since the part it was resumed from may have been another's.

    Returns
    -------
    dict
        ``{"bytes": the bytes downloaded}`` once ``part`` is the whole file
        and passes its checks, or ``{"error": why, "bytes": ...}``.
    """
    written = 0
    resumed = False
    restarted = False
    failures = 0
    # The most of the file a part has held, which an attempt must pass to
    # count as progress: a server that ignores the range starts it again
    furthest = 0
    for _ in range(MAX_ATTEMPTS):
        answer = download_once(url, part, size, timeout, user_agent)
        resumed = resumed or answer.get("resumed", False)
        written += answer.get("bytes", 0)
        if "missing" in answer:
            return {
                "error": f"the store does not have it ({answer['missing']})",
                "bytes": written,
            }
        if "error" not in answer:
            wrong = problem(part, size, md5, file_format)
            if wrong is None:
                return {"bytes": written}
            os.remove(part)
            if restarted or not resumed:
                return {"error": f"the download is wrong: {wrong}", "bytes": written}
            restarted, resumed, failures, furthest = True, False, 0, 0
            continue
        if not answer["retry"]:
            return {"error": answer["error"], "bytes": written}
        # Only attempts that got no further count toward the limit
        held = os.path.getsize(part) if os.path.exists(part) else 0
        failures = 0 if held > furthest else failures + 1
        furthest = max(furthest, held)
        if failures >= attempts:
            return {"error": answer["error"], "bytes": written}
        time.sleep(wait * 2 ** max(failures - 1, 0))
    return {"error": f"it was cut off {MAX_ATTEMPTS} times", "bytes": written}


def copy(
    source: str, part: str, size: Optional[int], file_format: Optional[str]
) -> Dict[str, Any]:
    """Copy a file on disk to ``part``, and check it.

    Returns
    -------
    dict
        ``{"bytes": the bytes copied}`` or ``{"error": why}``.
    """
    try:
        shutil.copyfile(source, part)
    except OSError as e:
        if os.path.exists(part):
            os.remove(part)
        return {"error": f"copying it failed: {type(e).__name__}: {e.strerror}"}
    wrong = problem(part, size, None, file_format)
    if wrong is not None:
        os.remove(part)
        return {"error": f"the copy is wrong: {wrong}"}
    return {"bytes": os.path.getsize(part)}


def read_manifest(directory: str) -> Dict[str, Dict[str, Any]]:
    """Return a run's manifest's files by path, or nothing if it has none to read."""
    try:
        with open(os.path.join(directory, MANIFEST)) as stream:
            manifest = json.load(stream)
        return {entry["path"]: entry for entry in manifest["files"]}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def write_manifest(directory: str, manifest: Dict[str, Any]) -> str:
    """Write a run's manifest, whole or not at all, and return its path."""
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, MANIFEST)
    temporary = os.path.join(directory, f".{MANIFEST}.{uuid.uuid4().hex[:8]}")
    try:
        with open(temporary, "w") as stream:
            stream.write(json.dumps(manifest, indent=2) + "\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)
    return path


def reusable(
    file: Dict[str, Any], recorded: Optional[Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    """Return what a staged file is, if it is complete and can be kept, else None.

    It is complete if it has the size its store gives or, when no store
    answered, the size its run's manifest records, and passes its format's
    check. Its MD5 is not read again, which would read every file, so it has
    the MD5 its manifest records it was checked against when it was staged,
    if it is that file, of that size, from that store, or None.
    """
    path = file["path"]
    if not os.path.isfile(path):
        return None
    size = file.get("size")
    if size is None and recorded is not None:
        size = recorded.get("size")
    if size is None or os.path.getsize(path) != size:
        return None
    if format_problem(path, file["format"]) is not None:
        return None
    keys = ("store", "url", "source_path")
    source = file if "store" in file else recorded
    where = {key: source[key] for key in keys if key in source}
    md5 = None
    if recorded is not None and recorded.get("size") == size:
        if all(recorded.get(key) == where.get(key) for key in keys):
            md5 = recorded.get("md5")
    return {"status": "reused", **where, "size": size, "md5": md5, "bytes": 0}


def stage_file(
    file: Dict[str, Any],
    recorded: Optional[Dict[str, Any]],
    overwrite: bool,
    timeout: float,
    user_agent: str,
    attempts: int = 3,
    wait: float = 2.0,
) -> Dict[str, Any]:
    """Stage one file, as ``_stage_one()`` does, failing it on an OSError.

    An error staging one file, such as a full disk, fails that file, not the
    whole request, so the others are staged and the manifest written.
    """
    try:
        return _stage_one(
            file, recorded, overwrite, timeout, user_agent, attempts, wait
        )
    except OSError as e:
        return {
            "status": "failed",
            "errors": {"staging": f"{type(e).__name__}: {e.strerror or e}"},
            "bytes": 0,
        }


def _stage_one(
    file: Dict[str, Any],
    recorded: Optional[Dict[str, Any]],
    overwrite: bool,
    timeout: float,
    user_agent: str,
    attempts: int = 3,
    wait: float = 2.0,
) -> Dict[str, Any]:
    """Stage one file, as ``resolve_input_data()`` found it, into its path.

    The store found to have it is tried first, then the others after it, in
    order.

    Returns
    -------
    dict
        ``{"status": "downloaded", "copied" or "reused", "store", "url" or
        "source_path", "size", "md5", "bytes"}``, where ``md5`` is the one
        checked, or None, and ``bytes`` what was downloaded or copied now, or
        ``{"status": "failed", "errors": {store: why}, "bytes"}``.
    """
    path = file["path"]
    part = path + PART
    if not overwrite:
        kept = reusable(file, recorded)
        if kept is not None:
            return kept
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if overwrite and os.path.exists(part):
        os.remove(part)

    # The stores that do not have it, or could not say, are not tried
    errors = {store: "the store does not have it" for store in file.get("missing", [])}
    errors.update(file.get("errors", {}))
    options = list(file["candidates"])
    if "store" in file:
        # The store found to have it first, then those after it
        index = [option["store"] for option in options].index(file["store"])
        options = options[index:]
    total = 0
    for number, option in enumerate(options):
        store = option["store"]
        if store in errors:
            continue
        if number == 0 and "store" in file:
            found = {"size": file.get("size"), "etag": file.get("etag")}
        else:
            found = locate(option, timeout, user_agent, attempts, wait)
            if "size" not in found:
                errors[store] = found.get("error", "the store does not have it")
                continue
        if "source_path" in option:
            answer = copy(option["source_path"], part, found["size"], file["format"])
            status, md5 = "copied", None
        else:
            md5 = etag_md5(found["etag"])
            answer = download(
                option["url"],
                part,
                found["size"],
                md5,
                file["format"],
                timeout,
                user_agent,
                attempts,
                wait,
            )
            status = "downloaded"
        total += answer.get("bytes", 0)
        if "error" in answer:
            errors[store] = answer["error"]
            continue
        os.replace(part, path)
        where = {
            key: option[key] for key in ("store", "url", "source_path") if key in option
        }
        return {
            "status": status,
            **where,
            "size": os.path.getsize(path),
            "md5": md5,
            "bytes": total,
        }
    if not errors:
        errors["stores"] = "no store may have this cycle"
    return {"status": "failed", "errors": errors, "bytes": total}


def locate(
    option: Dict[str, str], timeout: float, user_agent: str, attempts: int, wait: float
) -> Dict[str, Any]:
    """Ask one store whether it has a file, as ``_http.find()`` asks each."""
    if "source_path" in option:
        found = _http.on_disk(option["source_path"])
    else:
        found = _http.head_with_retries(
            option["url"], timeout, user_agent, attempts, wait
        )
    found.pop("retry", None)
    return found


def stage(
    cycles: List[Dict[str, Any]],
    header: Dict[str, Any],
    overwrite: bool,
    timeout: float,
    user_agent: str,
    connections: int,
) -> List[Dict[str, Any]]:
    """Stage every run's files, and write each run's manifest.

    ``cycles`` are the runs of ``resolve_input_data()``'s result, checked.
    ``header`` is the request as checked, recorded in each manifest. At most
    ``connections`` files are staged at once. A run's manifest keeps the
    entries an earlier request wrote for files this one does not ask for, such
    as its initial conditions when this one asks only for boundaries, so it
    lists every file staged in the run's directory.

    Returns
    -------
    list
        For each run, ``{"manifest": its path, "files": what
        ``stage_file()`` returned for each of its files}``.
    """
    recorded = []
    work = []
    for number, cycle in enumerate(cycles):
        entries = read_manifest(_run_directory(cycle))
        recorded.append(entries)
        for file in cycle["files"]:
            work.append((number, file, entries.get(file["path"])))

    def one(item):
        _, file, entry = item
        return stage_file(file, entry, overwrite, timeout, user_agent)

    workers = max(1, min(connections, len(work)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        staged = list(pool.map(one, work))

    results = []
    for number, cycle in enumerate(cycles):
        answers = [answer for (n, _, _), answer in zip(work, staged) if n == number]
        entries = dict(recorded[number])
        for file, answer in zip(cycle["files"], answers):
            entry = {key: file[key] for key in _ENTRY_KEYS}
            entry["source_cycle"] = cycle["source_cycle"]
            entry.update(
                {key: value for key, value in answer.items() if key != "bytes"}
            )
            entries[file["path"]] = entry
        listed = sorted(
            entries.values(),
            key=lambda entry: (
                entry.get("role") != "ics",
                entry.get("forecast_hour", 0),
                entry["path"],
            ),
        )
        manifest = {
            **header,
            "cycle": cycle["cycle"],
            "source_cycle": cycle["source_cycle"],
            "complete": all(entry.get("status") != "failed" for entry in listed),
            "files": listed,
        }
        path = write_manifest(_run_directory(cycle), manifest)
        results.append({"manifest": path, "files": answers})
    return results


# What a manifest records of each file, besides how it was staged
_ENTRY_KEYS = ("role", "forecast_hour", "valid_time", "name", "format", "path")


def _run_directory(cycle: Dict[str, Any]) -> str:
    """Return the directory of a run: that of its roles' directories."""
    return os.path.dirname(os.path.dirname(cycle["files"][0]["path"]))
