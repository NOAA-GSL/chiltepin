# SPDX-License-Identifier: Apache-2.0
"""Tests of staging files, against an HTTP server on this machine.

The server serves GRIB2-like files from memory, answers HEAD and range
requests, and can cut a transfer off, ignore a range, or send wrong bytes, so
downloads, resuming and the checks are tested without the internet.
"""

import hashlib
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from chiltepin.agents.data import _stage


def grib(size, fill=b"x"):
    """Return bytes that look like a GRIB2 file of ``size`` bytes."""
    return b"GRIB" + fill * (size - 8) + b"7777"


class Server:
    """An HTTP server of files, recording its requests, that can misbehave."""

    def __init__(self):
        self.files = {}
        self.requests = []
        # path -> how many bytes to send before cutting the next transfers off
        self.cut = {}
        # paths whose range requests are answered with the whole file
        self.ignore_range = set()
        # path -> bytes sent instead of the file, once
        self.wrong = {}
        # path -> statuses answered to its next GET requests
        self.status = {}
        self.etag = True
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send_file_headers(self, body, status, length=None):
                self.send_response(status)
                self.send_header(
                    "Content-Length", str(len(body) if length is None else length)
                )
                if server.etag:
                    digest = hashlib.md5(body).hexdigest()
                    self.send_header("ETag", f'"{digest}"')
                self.end_headers()

            def do_HEAD(self):
                server.requests.append(("HEAD", self.path, None))
                body = server.files.get(self.path)
                if body is None:
                    self.send_error(404)
                    return
                self.send_file_headers(body, 200)

            def do_GET(self):
                wanted = self.headers.get("Range")
                server.requests.append(("GET", self.path, wanted))
                statuses = server.status.get(self.path)
                if statuses:
                    self.send_error(statuses.pop(0))
                    return
                body = server.files.get(self.path)
                if body is None:
                    self.send_error(404)
                    return
                if self.path in server.wrong:
                    body = server.wrong.pop(self.path)
                start = 0
                if wanted and self.path not in server.ignore_range:
                    start = int(wanted.removeprefix("bytes=").rstrip("-"))
                    if start >= len(body):
                        self.send_error(416)
                        return
                    self.send_response(206)
                    self.send_header(
                        "Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}"
                    )
                    self.send_header("Content-Length", str(len(body) - start))
                    self.end_headers()
                else:
                    self.send_file_headers(body, 200)
                rest = body[start:]
                cut = server.cut.get(self.path)
                if cut is not None and cut[1] > 0:
                    cut[1] -= 1
                    self.wfile.write(rest[: cut[0]])
                    self.wfile.flush()
                    # Closing early cuts the transfer off
                    self.connection.close()
                    return
                self.wfile.write(rest)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(
            target=self.httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )

    def gets(self, path):
        return [request for request in self.requests if request[:2] == ("GET", path)]


@pytest.fixture
def server(monkeypatch):
    web = Server()
    web.thread.start()
    monkeypatch.setattr(_stage.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(_stage._http.time, "sleep", lambda seconds: None)
    yield web
    web.httpd.shutdown()
    web.httpd.server_close()
    web.thread.join()


def plan_file(tmp_path, server, name="f000", stores=("a",), found="a", **extra):
    """Return a file as ``resolve_input_data()`` gives it, found at a store."""
    candidates = [
        {"store": store, "url": f"{server.url}/{store}/{name}"} for store in stores
    ]
    file = {
        "role": "ics",
        "forecast_hour": 0,
        "valid_time": "2024-06-01T12:00:00Z",
        "name": name,
        "format": "grib2",
        "path": str(tmp_path / "2024060112" / "ics" / name),
        "candidates": candidates,
    }
    if found is not None:
        body = server.files[f"/{found}/{name}"]
        file.update(
            store=found,
            url=f"{server.url}/{found}/{name}",
            size=len(body),
            etag=f'"{hashlib.md5(body).hexdigest()}"',
        )
    file.update(extra)
    return file


def stage_one(file, recorded=None, overwrite=False):
    return _stage.stage_file(file, recorded, overwrite, timeout=5, user_agent="test")


def test_an_etag_is_an_md5_unless_it_is_of_parts():
    md5 = "d41d8cd98f00b204e9800998ecf8427e"
    assert _stage.etag_md5(f'"{md5}"') == md5
    assert _stage.etag_md5(f'W/"{md5.upper()}"') == md5
    assert _stage.etag_md5('"d41d8cd98f00b204e9800998ecf8427e-12"') is None
    assert _stage.etag_md5(None) is None
    assert _stage.etag_md5("") is None


@pytest.mark.parametrize(
    ("body", "wrong"),
    [
        (grib(100), None),
        (b"GRIB7777", None),
        (b"GRIB777", "it has 7 bytes, too few for GRIB2"),
        (b"<html>Not here</html>", "does not start with GRIB"),
        (grib(100)[:-1], "does not end with 7777, so it is cut off"),
    ],
)
def test_a_grib2_file_starts_and_ends_as_grib2_does(tmp_path, body, wrong):
    path = tmp_path / "file"
    path.write_bytes(body)
    found = _stage.format_problem(str(path), "grib2")
    assert (found is None) if wrong is None else (wrong in found)
    # Files of other formats are not checked
    assert _stage.format_problem(str(path), None) is None


def test_a_file_is_checked_by_its_size_format_and_md5(tmp_path):
    body = grib(64)
    path = tmp_path / "file"
    path.write_bytes(body)
    md5 = hashlib.md5(body).hexdigest()
    assert _stage.md5_of(str(path)) == md5
    assert _stage.problem(str(path), 64, md5, "grib2") is None
    assert _stage.problem(str(path), None, None, "grib2") is None
    assert "has 64 bytes, not the store's 65" in _stage.problem(
        str(path), 65, md5, None
    )
    assert "MD5" in _stage.problem(str(path), 64, "0" * 32, "grib2")


def test_a_file_is_downloaded_checked_and_put_in_place(tmp_path, server):
    server.files["/a/f000"] = grib(3000)
    file = plan_file(tmp_path, server)
    staged = stage_one(file)
    assert staged == {
        "status": "downloaded",
        "store": "a",
        "url": f"{server.url}/a/f000",
        "size": 3000,
        "md5": hashlib.md5(server.files["/a/f000"]).hexdigest(),
        "bytes": 3000,
    }
    assert open(file["path"], "rb").read() == server.files["/a/f000"]
    assert not os.path.exists(file["path"] + ".part")
    # Found already, so the store is not asked again before the download
    assert [r[0] for r in server.requests] == ["GET"]


def test_a_transfer_cut_off_is_resumed(tmp_path, server):
    server.files["/a/f000"] = grib(5000)
    server.cut["/a/f000"] = [1200, 2]
    file = plan_file(tmp_path, server)
    staged = stage_one(file)
    assert staged["status"] == "downloaded" and staged["bytes"] == 5000
    assert open(file["path"], "rb").read() == server.files["/a/f000"]
    # Each attempt resumes where the last stopped
    assert [r[2] for r in server.gets("/a/f000")] == [
        None,
        "bytes=1200-",
        "bytes=2400-",
    ]


def test_a_part_left_by_an_earlier_request_is_resumed(tmp_path, server):
    server.files["/a/f000"] = grib(4000)
    file = plan_file(tmp_path, server)
    os.makedirs(os.path.dirname(file["path"]))
    open(file["path"] + ".part", "wb").write(server.files["/a/f000"][:1000])
    staged = stage_one(file)
    assert staged["bytes"] == 3000
    assert open(file["path"], "rb").read() == server.files["/a/f000"]
    # Asked again from scratch, the part is not resumed
    open(file["path"] + ".part", "wb").write(b"old")
    os.remove(file["path"])
    assert stage_one(file, overwrite=True)["bytes"] == 4000
    assert server.gets("/a/f000")[-1][2] is None


def test_a_server_that_ignores_the_range_sends_the_whole_file(tmp_path, server):
    server.files["/a/f000"] = grib(2000)
    server.cut["/a/f000"] = [500, 1]
    server.ignore_range.add("/a/f000")
    file = plan_file(tmp_path, server)
    staged = stage_one(file)
    assert staged["status"] == "downloaded"
    assert open(file["path"], "rb").read() == server.files["/a/f000"]


def test_a_part_that_is_too_long_is_started_again(tmp_path, server):
    server.files["/a/f000"] = grib(1000)
    file = plan_file(tmp_path, server)
    os.makedirs(os.path.dirname(file["path"]))
    open(file["path"] + ".part", "wb").write(b"z" * 1500)
    assert stage_one(file)["status"] == "downloaded"
    # Known to be too long, so not resumed
    assert [r[2] for r in server.gets("/a/f000")] == [None]


def test_a_part_that_is_whole_is_not_asked_for_again(tmp_path, server):
    server.files["/a/f000"] = grib(1000)
    file = plan_file(tmp_path, server)
    os.makedirs(os.path.dirname(file["path"]))
    open(file["path"] + ".part", "wb").write(server.files["/a/f000"])
    staged = stage_one(file)
    assert staged["status"] == "downloaded" and staged["bytes"] == 0
    assert server.gets("/a/f000") == []


def test_a_part_that_is_whole_with_no_size_is_started_again(tmp_path, server):
    # A store that gives no size answers the range past the end with 416
    server.files["/a/f000"] = grib(1000)
    file = plan_file(tmp_path, server, size=None)
    os.makedirs(os.path.dirname(file["path"]))
    open(file["path"] + ".part", "wb").write(server.files["/a/f000"])
    assert stage_one(file)["status"] == "downloaded"
    assert [r[2] for r in server.gets("/a/f000")] == ["bytes=1000-", None]


def test_a_wrong_resumed_download_is_downloaded_again_once(tmp_path, server):
    body = grib(1000)
    server.files["/a/f000"] = body
    file = plan_file(tmp_path, server)
    # A part of another file, such as one a store had before it changed
    os.makedirs(os.path.dirname(file["path"]))
    open(file["path"] + ".part", "wb").write(grib(1000, b"y")[:400])
    staged = stage_one(file)
    assert staged["status"] == "downloaded" and staged["bytes"] == 1600
    assert open(file["path"], "rb").read() == body
    assert [r[2] for r in server.gets("/a/f000")] == ["bytes=400-", None]


def test_a_wrong_download_from_the_start_is_not_downloaded_again(tmp_path, server):
    server.files["/a/f000"] = grib(1000)
    server.wrong["/a/f000"] = grib(1000, b"y")
    staged = stage_one(plan_file(tmp_path, server))
    assert staged["errors"] == {
        "a": "the download is wrong: its MD5 is not the one the store gives"
    }
    assert len(server.gets("/a/f000")) == 1


def test_a_slow_link_that_makes_progress_keeps_going(tmp_path, server):
    # Cut off seven times, each after more of the file, beyond 3 attempts
    server.files["/a/f000"] = grib(8000)
    server.cut["/a/f000"] = [1000, 7]
    staged = stage_one(plan_file(tmp_path, server))
    assert staged["status"] == "downloaded"
    assert len(server.gets("/a/f000")) == 8


def test_a_server_that_starts_again_each_time_is_not_progress(tmp_path, server):
    # It ignores the range and is cut off at the same place each time
    server.files["/a/f000"] = grib(8000)
    server.cut["/a/f000"] = [1000, 10]
    server.ignore_range.add("/a/f000")
    staged = stage_one(plan_file(tmp_path, server))
    assert staged["errors"]["a"].startswith("the transfer was cut off after")
    # The first attempt gets 1000 bytes, and the next three get no further
    assert len(server.gets("/a/f000")) == 4


def test_a_part_dropped_as_too_long_is_not_a_resumed_download(tmp_path, server):
    server.files["/a/f000"] = grib(1000)
    server.wrong["/a/f000"] = grib(1000, b"y")
    file = plan_file(tmp_path, server)
    os.makedirs(os.path.dirname(file["path"]))
    open(file["path"] + ".part", "wb").write(b"z" * 1500)
    staged = stage_one(file)
    # Downloaded from the start, and wrong, so not downloaded again
    assert "the download is wrong" in staged["errors"]["a"]
    assert len(server.gets("/a/f000")) == 1


def test_a_download_cut_off_too_often_stops(tmp_path, server, monkeypatch):
    monkeypatch.setattr(_stage, "MAX_ATTEMPTS", 4)
    server.files["/a/f000"] = grib(8000)
    server.cut["/a/f000"] = [1000, 7]
    staged = stage_one(plan_file(tmp_path, server))
    assert staged["errors"] == {"a": "it was cut off 4 times"}
    assert staged["bytes"] == 4000


def test_a_download_wrong_twice_fails(tmp_path, server):
    server.files["/a/f000"] = grib(1000)
    file = plan_file(tmp_path, server, size=999)
    staged = stage_one(file)
    assert staged["status"] == "failed"
    assert staged["errors"] == {
        "a": "the download is wrong: it has 1000 bytes, not the store's 999"
    }
    assert not os.path.exists(file["path"]) and not os.path.exists(
        file["path"] + ".part"
    )


@pytest.mark.parametrize(
    ("statuses", "outcome", "gets"),
    [
        ([503, 503], "downloaded", 3),
        ([503, 503, 503], "HTTP 503", 3),
        ([401], "HTTP 401", 1),
        ([404], "the store does not have it (404)", 1),
    ],
)
def test_failing_downloads_are_tried_again_while_they_may_succeed(
    tmp_path, server, statuses, outcome, gets
):
    server.files["/a/f000"] = grib(100)
    server.status["/a/f000"] = list(statuses)
    staged = stage_one(plan_file(tmp_path, server))
    if outcome == "downloaded":
        assert staged["status"] == "downloaded"
    else:
        assert outcome in staged["errors"]["a"]
    assert len(server.gets("/a/f000")) == gets


def test_a_server_that_cannot_be_reached_is_tried_again(tmp_path, server):
    server.files["/a/f000"] = grib(100)
    file = plan_file(tmp_path, server)
    # Nothing listens on the server's port once it is closed
    server.httpd.shutdown()
    server.httpd.server_close()
    staged = stage_one(file)
    assert staged["status"] == "failed"
    assert staged["errors"]["a"].startswith("URLError: ")


def test_a_file_that_fails_at_one_store_is_taken_from_the_next(tmp_path, server):
    server.files["/a/f000"] = grib(100)
    server.files["/b/f000"] = grib(100)
    server.status["/a/f000"] = [401]
    file = plan_file(tmp_path, server, stores=("a", "b"))
    staged = stage_one(file)
    assert staged["status"] == "downloaded" and staged["store"] == "b"
    # The next store is asked first, as it was not asked before
    assert ("HEAD", "/b/f000", None) in server.requests


def test_stores_that_did_not_have_it_or_could_not_say_are_not_tried(tmp_path, server):
    server.files["/a/f000"] = grib(100)
    server.files["/c/f000"] = grib(100)
    file = plan_file(
        tmp_path,
        server,
        stores=("a", "b", "c"),
        found=None,
        missing=["a"],
        errors={"b": "HTTP 503 Busy"},
    )
    staged = stage_one(file)
    assert staged["store"] == "c"
    assert all(not path.startswith(("/a", "/b")) for _, path, _ in server.requests)
    # No store left to try
    file["candidates"] = file["candidates"][:2]
    staged = stage_one(file, overwrite=True)
    assert staged == {
        "status": "failed",
        "errors": {"a": "the store does not have it", "b": "HTTP 503 Busy"},
        "bytes": 0,
    }


def test_a_later_store_found_without_the_file_is_skipped(tmp_path, server):
    server.files["/a/f000"] = grib(100)
    server.status["/a/f000"] = [401]
    file = plan_file(tmp_path, server, stores=("a", "b"))
    staged = stage_one(file)
    assert staged["errors"] == {
        "a": "HTTP 401 Unauthorized",
        "b": "the store does not have it",
    }


def test_a_file_with_no_store_for_its_cycle(tmp_path, server):
    server.files["/a/f000"] = grib(100)
    file = plan_file(tmp_path, server, found=None)
    file["candidates"] = []
    assert stage_one(file)["errors"] == {"stores": "no store may have this cycle"}


def test_a_file_on_disk_is_copied_and_checked(tmp_path):
    source = tmp_path / "archive" / "gfs.f000"
    source.parent.mkdir()
    source.write_bytes(grib(500))
    file = {
        "name": "f000",
        "format": "grib2",
        "path": str(tmp_path / "stage" / "f000"),
        "candidates": [{"store": "archive", "source_path": str(source)}],
        "store": "archive",
        "source_path": str(source),
        "size": 500,
        "etag": None,
    }
    staged = stage_one(file)
    assert staged == {
        "status": "copied",
        "store": "archive",
        "source_path": str(source),
        "size": 500,
        "md5": None,
        "bytes": 500,
    }
    assert open(file["path"], "rb").read() == source.read_bytes()
    # A copy is the file's own, not a link to the source
    assert not os.path.islink(file["path"])
    # One that is not GRIB2, or cannot be read, fails
    source.write_bytes(b"not grib" * 10)
    file["size"] = 80
    assert (
        "the copy is wrong: it does not start with GRIB"
        in (stage_one(file, overwrite=True)["errors"]["archive"])
    )
    os.remove(source)
    assert (
        "copying it failed: FileNotFoundError"
        in (stage_one(file, overwrite=True)["errors"]["archive"])
    )


def test_a_later_store_on_disk_is_looked_at(tmp_path, server):
    source = tmp_path / "f000.grib2"
    source.write_bytes(grib(200))
    server.files["/a/f000"] = grib(100)
    server.status["/a/f000"] = [401]
    file = plan_file(tmp_path, server)
    file["candidates"].append({"store": "disk", "source_path": str(source)})
    staged = stage_one(file)
    assert staged["status"] == "copied" and staged["size"] == 200


def test_a_staged_file_is_kept(tmp_path, server):
    server.files["/a/f000"] = grib(300)
    file = plan_file(tmp_path, server)
    assert stage_one(file)["status"] == "downloaded"
    md5 = hashlib.md5(server.files["/a/f000"]).hexdigest()
    # Without a manifest, it is not known to have been checked
    assert stage_one(file) == {
        "status": "reused",
        "store": "a",
        "url": f"{server.url}/a/f000",
        "size": 300,
        "md5": None,
        "bytes": 0,
    }
    # With its manifest's entry, it has the MD5 it was checked against
    recorded = {"store": "a", "url": f"{server.url}/a/f000", "size": 300, "md5": md5}
    assert stage_one(file, recorded)["md5"] == md5
    # Unless the entry is of another store's file
    assert stage_one(file, {**recorded, "store": "b"})["md5"] is None
    assert len(server.gets("/a/f000")) == 1
    # One of another size, or cut off, is staged again
    with open(file["path"], "ab") as stream:
        stream.write(b"more")
    assert stage_one(file)["status"] == "downloaded"
    with open(file["path"], "r+b") as stream:
        stream.truncate(300 - 1)
    file["size"] = 299
    assert stage_one(file)["status"] != "reused"


def test_a_staged_file_no_store_has_now_is_kept_as_its_manifest_records(
    tmp_path, server
):
    server.files["/a/f000"] = grib(300)
    file = plan_file(tmp_path, server)
    stage_one(file)
    # The store dropped it, as NOMADS drops old cycles
    gone = plan_file(tmp_path, server, found=None, missing=["a"])
    recorded = {"name": "f000", "store": "a", "url": "where", "size": 300, "md5": "m"}
    assert stage_one(gone, recorded) == {
        "status": "reused",
        "store": "a",
        "url": "where",
        "size": 300,
        "md5": "m",
        "bytes": 0,
    }
    # Without a manifest's size it is not known to be whole
    assert stage_one(gone)["status"] == "failed"
    assert stage_one(gone, {**recorded, "size": 301})["status"] == "failed"


def test_a_copy_that_fails_leaves_no_part(tmp_path, monkeypatch):
    def fail(source, destination):
        open(destination, "wb").write(b"GRIB")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(_stage.shutil, "copyfile", fail)
    part = tmp_path / "f.part"
    assert _stage.copy(str(tmp_path / "src"), str(part), 10, "grib2") == {
        "error": "copying it failed: OSError: No space left on device"
    }
    assert not part.exists()


def test_an_error_staging_a_file_fails_only_that_file(tmp_path, server, monkeypatch):
    server.files["/a/f000"] = grib(100)

    def full(source, destination):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(_stage.os, "replace", full)
    assert stage_one(plan_file(tmp_path, server)) == {
        "status": "failed",
        "errors": {"staging": "OSError: No space left on device"},
        "bytes": 0,
    }

    def bare(source, destination):
        raise OSError("disk gone")

    # One without a strerror says what it is
    monkeypatch.setattr(_stage.os, "replace", bare)
    assert stage_one(plan_file(tmp_path, server))["errors"] == {
        "staging": "OSError: disk gone"
    }


def test_a_directory_that_cannot_be_made_fails_the_file(tmp_path, server):
    server.files["/a/f000"] = grib(100)
    blocker = tmp_path / "2024060112"
    blocker.write_text("a file where the directory goes")
    staged = stage_one(plan_file(tmp_path, server))
    assert staged["status"] == "failed"
    assert staged["errors"]["staging"].startswith(
        ("FileExistsError", "NotADirectoryError")
    )


def test_manifests_are_written_whole_and_read_back(tmp_path):
    manifest = {"cycle": "2024060112", "files": [{"path": "/r/a", "size": 1}]}
    path = _stage.write_manifest(str(tmp_path / "run"), manifest)
    assert path == str(tmp_path / "run" / "input_data.json")
    assert json.loads(open(path).read()) == manifest
    assert sorted(os.listdir(tmp_path / "run")) == ["input_data.json"]
    assert _stage.read_manifest(str(tmp_path / "run")) == {
        "/r/a": {"path": "/r/a", "size": 1}
    }
    # A manifest that is missing or cannot be read has nothing
    assert _stage.read_manifest(str(tmp_path / "none")) == {}
    (tmp_path / "run" / "input_data.json").write_text("{not json")
    assert _stage.read_manifest(str(tmp_path / "run")) == {}


def test_a_manifest_that_cannot_be_written_leaves_nothing(tmp_path, monkeypatch):
    def fail(source, destination):
        raise OSError("disk full")

    monkeypatch.setattr(_stage.os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        _stage.write_manifest(str(tmp_path), {"files": []})
    assert os.listdir(tmp_path) == []


def test_every_run_is_staged_and_has_a_manifest(tmp_path, server):
    for hour in ("f000", "f006", "f012"):
        server.files[f"/a/{hour}"] = grib(100)
    first = {
        "cycle": "2024060112",
        "source_cycle": "2024060112",
        "files": [plan_file(tmp_path, server, name) for name in ("f000", "f006")],
    }
    lost = plan_file(tmp_path / "later", server, "f012", found=None, missing=["a"])
    lost["path"] = str(tmp_path / "2024060200" / "lbcs" / "f012")
    second = {"cycle": "2024060200", "source_cycle": "2024060200", "files": [lost]}
    results = _stage.stage([first, second], {"source": "GFS"}, False, 5, "test", 2)
    assert [run["manifest"] for run in results] == [
        str(tmp_path / "2024060112" / "input_data.json"),
        str(tmp_path / "2024060200" / "input_data.json"),
    ]
    assert [answer["status"] for answer in results[0]["files"]] == ["downloaded"] * 2
    manifest = json.loads(open(results[0]["manifest"]).read())
    assert manifest["source"] == "GFS" and manifest["complete"] is True
    assert manifest["cycle"] == manifest["source_cycle"] == "2024060112"
    entry = manifest["files"][0]
    assert set(entry) == {
        "role",
        "forecast_hour",
        "valid_time",
        "name",
        "format",
        "path",
        "source_cycle",
        "status",
        "store",
        "url",
        "size",
        "md5",
    }
    later = json.loads(open(results[1]["manifest"]).read())
    assert later["complete"] is False
    assert later["files"][0]["status"] == "failed"
    assert later["files"][0]["errors"] == {"a": "the store does not have it"}
    # Staged again, the files are kept, with the MD5 the manifest records
    again = _stage.stage([first], {"source": "GFS"}, False, 5, "test", 2)
    assert [answer["status"] for answer in again[0]["files"]] == ["reused"] * 2
    assert again[0]["files"][0]["md5"] == entry["md5"]
    assert entry["md5"] is not None


def test_a_run_s_manifest_keeps_what_another_request_staged(tmp_path, server):
    for hour in ("f000", "f006"):
        server.files[f"/a/{hour}"] = grib(100)
    ics = plan_file(tmp_path, server, "f000")
    lbc = plan_file(tmp_path, server, "f006")
    lbc.update(role="lbcs", forecast_hour=6)
    lbc["path"] = str(tmp_path / "2024060112" / "lbcs" / "f006")
    run = {"cycle": "2024060112", "source_cycle": "2024060112"}
    # The boundaries first, then the initial conditions, in two requests
    _stage.stage([{**run, "files": [lbc]}], {"ics_or_lbcs": "lbcs"}, False, 5, "t", 2)
    (result,) = _stage.stage(
        [{**run, "files": [ics]}], {"ics_or_lbcs": "ics"}, False, 5, "t", 2
    )
    manifest = json.loads(open(result["manifest"]).read())
    # Both are listed, the initial conditions first, as the last request wrote it
    assert [entry["path"] for entry in manifest["files"]] == [ics["path"], lbc["path"]]
    assert manifest["ics_or_lbcs"] == "ics" and manifest["complete"] is True
    # The answer is of this request's files alone
    assert len(result["files"]) == 1
    # A file of the same name in each role's directory is listed twice
    twin = plan_file(tmp_path, server, "f006")
    twin["path"] = str(tmp_path / "2024060112" / "ics" / "f006")
    (result,) = _stage.stage([{**run, "files": [twin]}], {}, False, 5, "t", 2)
    manifest = json.loads(open(result["manifest"]).read())
    assert [entry["path"] for entry in manifest["files"]] == [
        ics["path"],
        twin["path"],
        lbc["path"],
    ]
