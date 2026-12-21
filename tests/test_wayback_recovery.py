import gzip
import hashlib
import json
from datetime import date

import pytest

from pipeline.recovery import replay_sources
from pipeline.recovery.classify_recovery import notice_info
from pipeline.recovery.wayback_recovery import replay_url


def closest(path):
    return {
        "available": True,
        "status": "200",
        "timestamp": "20200708191510",
        "url": "http://web.archive.org/web/20200708191510/https://www.foxnews.com"
        + path,
    }


def test_replay_requires_exact_path():
    path = "/story/test"
    result = closest(path)
    assert (
        replay_url(result, path) == "https://web.archive.org/web/20200708191510id_/"
        "https://www.foxnews.com/story/test"
    )
    assert replay_url(result, path + "-other") is None
    assert replay_url(dict(result, status="404"), path) is None
    assert replay_url(dict(result, timestamp="19990909010101"), path) is None
    assert (
        replay_url(
            dict(result, url=result["url"].replace("web.archive.org", "example.org")),
            path,
        )
        is None
    )


def test_site_date_not_capture_date():
    html = """<meta name="dc.date" content="2015-03-25">
    <time> May 10, 2004 9:19am EDT</time>
    <div class="article-body"><p>First line</p></div>"""
    r = replay_sources.parse_capture(html)
    assert r["published"] == date(2004, 5, 10)
    assert r["raw"] == "First line"
    assert notice_info("This is a transcript of Special Report, September 28th, 2005.")[
        1
    ] == date(2005, 9, 28)


def test_replay_requires_live_miss_and_intact_html(tmp_path, monkeypatch):
    path = "/story/a"
    info = closest(path)
    data = b"<div class='article-body'><p>Text</p></div>"
    row = {
        "path": path,
        "lookup": {"archived_snapshots": {"closest": info}},
        "status": 200,
        "requested": replay_url(info, path),
        "checked_at": "2026-12-19",
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    cache = tmp_path / "wayback"
    cache.mkdir()
    (cache / "a.json").write_text(json.dumps(row))
    monkeypatch.setattr(replay_sources, "STORIES", tmp_path)
    monkeypatch.setattr(replay_sources, "CACHE", cache)
    monkeypatch.setattr(replay_sources, "frame", list)
    monkeypatch.setattr(replay_sources, "read", lambda p: {"status": 200})
    assert not replay_sources.archived([path])
    monkeypatch.setattr(replay_sources, "read", lambda p: {"status": 404})
    html = cache / "a.html.gz"
    html.write_bytes(gzip.compress(data))
    assert replay_sources.archived([path])[path]["raw"] == "Text"
    html.write_bytes(gzip.compress(b"changed"))
    with pytest.raises(ValueError, match="Changed snapshot"):
        replay_sources.archived([path])


@pytest.mark.parametrize(
    ("interval", "path"),
    [
        (5, "https://archive.org/wayback/available"),
        (
            35,
            "https://web.archive.org/web/20000101000000id_/"
            "https://www.foxnews.com/story/example",
        ),
    ],
)
def test_real_session_spacing(tmp_path, monkeypatch, interval, path):
    from unittest.mock import Mock

    import requests

    from pipeline.recovery import wayback_recovery as wb

    monkeypatch.setattr(wb, "CACHE", tmp_path)
    response = requests.Response()
    response.status_code = 200
    send = Mock(return_value=response)
    monkeypatch.setattr(requests.Session, "send", send)
    clock = [10000.0]
    monkeypatch.setattr(wb.time, "time", lambda: clock[0])
    monkeypatch.setattr(
        wb.time, "sleep", lambda delay: clock.__setitem__(0, clock[0] + delay)
    )
    with wb.client(interval) as session:
        wb.request(session, path)
        wb.request(session, path)
    assert send.call_count == 2
    assert clock[0] == 10000 + interval


@pytest.mark.parametrize(("delay", "expected"), [(None, 1800), ("7200", 7200)])
def test_real_session_stops_and_remembers_delay(tmp_path, monkeypatch, delay, expected):
    from unittest.mock import Mock

    import requests
    from wayback.exceptions import RateLimitError

    from pipeline.recovery import wayback_recovery as wb

    monkeypatch.setattr(wb, "CACHE", tmp_path)
    monkeypatch.setattr(wb.time, "time", lambda: 10000.0)
    response = requests.Response()
    response.status_code = 429
    response.raw = Mock()
    response.raw.stream.return_value = []
    if delay:
        response.headers["Retry-After"] = delay
    send = Mock(return_value=response)
    monkeypatch.setattr(requests.Session, "send", send)
    with wb.client(35) as session, pytest.raises(RateLimitError):
        wb.request(
            session,
            "https://web.archive.org/web/20000101000000id_/"
            "https://www.foxnews.com/story/test",
        )
    assert send.call_count == 1
    assert json.loads((tmp_path / "pause").read_text())["until"] == 10000 + expected
    with pytest.raises(RuntimeError, match="Archive paused"):
        wb.main()
    assert send.call_count == 1


def test_resume_skips_lookup(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from pipeline.recovery import wayback_recovery as wb

    monkeypatch.setattr(wb, "CACHE", tmp_path)
    path = "/story/known"
    lookup = {"archived_snapshots": {"closest": closest(path)}}
    session = Mock()
    session.get.return_value.status_code = 200
    session.get.return_value.json.return_value = lookup
    dest = wb.discover(session, path)
    assert wb.discover(session, path) == dest
    assert session.get.call_count == 1
    session.get.return_value.content = b"body"
    session.get.return_value.headers = {}
    wb.playback(session, dest)
    assert wb.discover(session, path) is None
    assert session.get.call_count == 2


def test_low_disk_stops_before_request(monkeypatch):
    from unittest.mock import Mock

    from pipeline.recovery import wayback_recovery as wb

    session = Mock()
    monkeypatch.setattr(wb.shutil, "disk_usage", lambda path: Mock(free=0))
    with pytest.raises(RuntimeError, match="512 MiB"):
        wb.request(session, "https://archive.org/wayback/available")
    session.get.assert_not_called()
