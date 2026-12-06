# SPDX-License-Identifier: Apache-2.0
"""Tests of finding which store has each file, with the HTTP requests stood in."""

import http.client
import socket
import threading
import urllib.error

import pytest

from chiltepin.agents.data import _http


class Answer:
    """What a stand-in server answers a HEAD request with."""

    def __init__(self, headers):
        self.headers = headers

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def http_error(url, code, reason="Nope", headers=None):
    return urllib.error.HTTPError(url, code, reason, headers or {}, None)


@pytest.fixture
def server(monkeypatch):
    """Stand in for every server: ``answers`` maps a URL to its answers in turn.

    An answer is a dict of headers, an exception to raise, or a status that
    raises its HTTPError. The requests and the waits between them are recorded.
    """
    calls = {"requests": [], "waits": [], "answers": {}}
    lock = threading.Lock()

    def urlopen(request, timeout):
        with lock:
            calls["requests"].append(
                (request.full_url, request.get_method(), request.headers, timeout)
            )
            answers = calls["answers"][request.full_url]
            answer = answers.pop(0) if len(answers) > 1 else answers[0]
        if isinstance(answer, int):
            raise http_error(request.full_url, answer)
        if isinstance(answer, BaseException):
            raise answer
        return Answer(answer)

    monkeypatch.setattr(_http.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(_http.time, "sleep", calls["waits"].append)
    return calls


def test_a_file_a_server_has(server):
    server["answers"]["https://a/f"] = [{"Content-Length": "42", "ETag": '"abc"'}]
    assert _http.head("https://a/f", 30.0, "agent/1") == {"size": 42, "etag": '"abc"'}
    ((url, method, headers, timeout),) = server["requests"]
    assert (url, method, timeout) == ("https://a/f", "HEAD", 30.0)
    assert headers == {"User-agent": "agent/1"}
    # A server that does not say the size or ETag
    server["answers"]["https://a/g"] = [{}]
    assert _http.head("https://a/g", 1, "x") == {"size": None, "etag": None}
    server["answers"]["https://a/h"] = [{"Content-Length": "many"}]
    assert _http.head("https://a/h", 1, "x")["size"] is None


@pytest.mark.parametrize("status", [404, 410])
def test_a_file_a_server_does_not_have(server, status):
    server["answers"]["https://a/f"] = [status]
    assert _http.head("https://a/f", 1, "x") == {"missing": status}


@pytest.mark.parametrize(
    ("answer", "error", "retry"),
    [
        (503, "HTTP 503 Nope", True),
        (429, "HTTP 429 Nope", True),
        (401, "HTTP 401 Nope", False),
        # A server that blocks a client, which is not a missing file
        (403, "HTTP 403 Nope", False),
        (urllib.error.URLError("no route"), "URLError: no route", True),
        (socket.timeout("timed out"), "TimeoutError: timed out", True),
        (ConnectionResetError("reset"), "ConnectionResetError: reset", True),
        (http.client.RemoteDisconnected("gone"), "RemoteDisconnected: gone", True),
        (http.client.HTTPException("garbled"), "HTTPException: garbled", True),
    ],
)
def test_an_answer_that_says_nothing_either_way(server, answer, error, retry):
    server["answers"]["https://a/f"] = [answer]
    assert _http.head("https://a/f", 1, "x") == {"error": error, "retry": retry}


def test_a_server_that_fails_is_asked_again_after_longer_waits(server):
    server["answers"]["https://a/f"] = [
        503,
        socket.timeout("slow"),
        {"Content-Length": "7"},
    ]
    answer = _http.head_with_retries("https://a/f", 1, "x", attempts=3, wait=2.0)
    assert answer == {"size": 7, "etag": None}
    assert server["waits"] == [2.0, 4.0]
    # It stops when its attempts are used up, and says why
    server["waits"].clear()
    server["answers"]["https://a/g"] = [503]
    answer = _http.head_with_retries("https://a/g", 1, "x", attempts=3, wait=1.0)
    assert answer == {"error": "HTTP 503 Nope"}
    assert server["waits"] == [1.0, 2.0]


def test_a_server_s_retry_after_is_waited_for(server):
    url = "https://a/f"
    busy = http_error(url, 429, "Slow down", {"Retry-After": " 30 "})
    server["answers"][url] = [busy]
    assert _http.head(url, 1, "x") == {
        "error": "HTTP 429 Slow down",
        "retry": True,
        "wait": 30.0,
    }
    # Waited for, if longer than the doubling wait, up to a minute
    server["answers"][url] = [
        busy,
        http_error(url, 503, "Busy", {"Retry-After": "600"}),
        {},
    ]
    assert _http.head_with_retries(url, 1, "x", 3, 2.0) == {"size": None, "etag": None}
    assert server["waits"] == [30.0, 60.0]
    # A date, rather than seconds, is not read
    server["answers"][url] = [
        http_error(url, 503, "Busy", {"Retry-After": "Wed, 21 Oct"})
    ]
    assert "wait" not in _http.head(url, 1, "x")


def test_an_answer_that_will_not_change_is_not_asked_again(server):
    server["answers"]["https://a/f"] = [401]
    assert _http.head_with_retries("https://a/f", 1, "x", 3, 1.0) == {
        "error": "HTTP 401 Nope"
    }
    server["answers"]["https://a/g"] = [404]
    assert _http.head_with_retries("https://a/g", 1, "x", 3, 1.0) == {"missing": 404}
    assert server["waits"] == [] and len(server["requests"]) == 2


def test_each_file_is_found_at_the_first_store_that_has_it(server):
    server["answers"].update(
        {
            "https://aws/f0": [{"Content-Length": "10", "ETag": '"e0"'}],
            "https://aws/f6": [404],
            "https://nomads/f6": [{"Content-Length": "16"}],
            "https://aws/f12": [404],
            "https://nomads/f12": [503],
        }
    )

    def stores(name):
        return [
            {"store": "aws", "url": f"https://aws/{name}"},
            {"store": "nomads", "url": f"https://nomads/{name}"},
        ]

    found = _http.find(
        [stores("f0"), stores("f6"), stores("f12"), []],
        timeout=5,
        user_agent="x",
        connections=2,
        attempts=2,
        wait=0.5,
    )
    assert found == [
        {"store": "aws", "url": "https://aws/f0", "size": 10, "etag": '"e0"'},
        {"store": "nomads", "url": "https://nomads/f6", "size": 16, "etag": None},
        {"missing": ["aws"], "errors": {"nomads": "HTTP 503 Nope"}},
        {"missing": [], "errors": {}},
    ]
    # The first store's answer was enough for the first file
    assert "https://nomads/f0" not in [call[0] for call in server["requests"]]


def test_a_store_that_keeps_failing_is_not_asked_again(server):
    for number in range(6):
        server["answers"][f"https://down/f{number}"] = [socket.timeout("slow")]
        server["answers"][f"https://up/f{number}"] = [{"Content-Length": "5"}]
    candidates = [
        [
            {"store": "down", "url": f"https://down/f{number}"},
            {"store": "up", "url": f"https://up/f{number}"},
        ]
        for number in range(6)
    ]
    # One connection, so the files are asked about in order
    found = _http.find(candidates, 1, "x", connections=1, attempts=2, wait=0.5)
    assert [answer["store"] for answer in found] == ["up"] * 6
    asked = [call[0] for call in server["requests"] if "down" in call[0]]
    # Two attempts for each of the first three files, then none
    assert asked == [f"https://down/f{n}" for n in (0, 0, 1, 1, 2, 2)]
    # A file none has says the store was not asked
    server["requests"].clear()
    server["answers"]["https://down/g"] = [socket.timeout("slow")]
    lost = _http.find(
        [[{"store": "down", "url": f"https://down/f{n}"}] for n in range(3)]
        + [[{"store": "down", "url": "https://down/g"}]],
        1,
        "x",
        connections=1,
        attempts=1,
    )
    assert lost[-1] == {
        "missing": [],
        "errors": {
            "down": "not asked, since down could not answer for 3 files in a row"
        },
    }


def test_a_store_that_answers_again_is_asked_again(server):
    # Failures that are not in a row do not stop the store being asked
    answers = [
        socket.timeout("slow"),
        socket.timeout("slow"),
        {},
        socket.timeout("slow"),
    ]
    for number, answer in enumerate(answers + [{}]):
        server["answers"][f"https://a/f{number}"] = [answer]
    found = _http.find(
        [[{"store": "a", "url": f"https://a/f{n}"}] for n in range(5)],
        1,
        "x",
        connections=1,
        attempts=1,
    )
    assert "store" in found[2] and "store" in found[4]
    assert len(server["requests"]) == 5


def test_a_file_on_disk_is_found_by_looking(tmp_path, server):
    there = tmp_path / "f000"
    there.write_bytes(b"x" * 12)
    assert _http.on_disk(str(there)) == {"size": 12, "etag": None}
    assert _http.on_disk(str(tmp_path / "none")) == {"missing": "not found"}
    assert _http.on_disk(str(tmp_path)) == {"missing": "not a regular file"}
    # A file in a directory that cannot be read is an error, not missing
    (tmp_path / "file").write_text("x")
    answer = _http.on_disk(str(tmp_path / "file" / "f000"))
    assert answer == {"error": "NotADirectoryError: Not a directory", "retry": False}
    server["answers"]["https://web/f0"] = [{}]
    found = _http.find(
        [
            [{"store": "disk", "source_path": str(there)}],
            [
                {"store": "disk", "source_path": str(tmp_path / "file" / "f0")},
                {"store": "web", "url": "https://web/f0"},
            ],
        ],
        5,
        "x",
        2,
    )
    assert found[0] == {
        "store": "disk",
        "source_path": str(there),
        "size": 12,
        "etag": None,
    }
    # The disk store could not say, so the next store is asked
    assert found[1] == {
        "store": "web",
        "url": "https://web/f0",
        "size": None,
        "etag": None,
    }


def test_no_files_need_no_requests(server):
    assert _http.find([], 5, "x", 4) == []
    assert server["requests"] == []
