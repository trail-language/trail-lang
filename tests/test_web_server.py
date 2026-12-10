"""The web console's HTTP surface: the routes `trail web` advertises must answer.

Regression guard for the handler methods being private (`_do_GET`): BaseHTTPRequestHandler
dispatches on `do_<METHOD>`, so a leading underscore made every request 501.
"""
from __future__ import annotations

import json
import threading
from http.server import HTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from trail.web.server import REPLHandler


@pytest.fixture()
def base_url():
    server = HTTPServer(("127.0.0.1", 0), REPLHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


def _post(url: str, payload: dict | None = None):
    body = json.dumps(payload or {}).encode()
    req = Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req) as r:
        return r.status, json.loads(r.read())


def test_index_serves_the_console(base_url):
    with urlopen(base_url + "/") as r:
        assert r.status == 200
        assert b"<html" in r.read().lower()


def test_create_session_and_execute(base_url):
    status, created = _post(base_url + "/api/sessions")
    assert status == 200
    sid = created["session_id"]

    _, entry = _post(f"{base_url}/api/sessions/{sid}/execute", {"input": "income.revenue"})
    assert entry["type"] == "result", entry
    assert entry["output"]["rows"] == 48

    with urlopen(f"{base_url}/api/sessions/{sid}/history") as r:
        assert len(json.loads(r.read())) == 1


def test_unknown_route_is_404_not_501(base_url):
    with pytest.raises(HTTPError) as e:
        urlopen(base_url + "/nope")
    assert e.value.code == 404
