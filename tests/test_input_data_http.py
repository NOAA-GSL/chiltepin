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


def http_error(url, code, reason="Nope"):
    return urllib.error.HTTPError(url, code, reason, {}, None)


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


@pytest.mark.parametrize("status", [403, 404, 410])
def test_a_file_a_server_does_not_have(server, status):
    server["answers"]["https://a/f"] = [status]
    assert _http.head("https://a/f", 1, "x") == {"missing": status}


@pytest.mark.parametrize(
    ("answer", "error", "retry"),
    [
        (503, "HTTP 503 Nope", True),
        (429, "HTTP 429 Nope", True),
        (401, "HTTP 401 Nope", False),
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


def test_no_files_need_no_requests(server):
    assert _http.find([], 5, "x", 4) == []
    assert server["requests"] == []
