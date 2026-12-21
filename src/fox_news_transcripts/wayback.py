"""Rate-limit archive requests and verify saved captures before parsing."""

import fcntl
import gzip
import hashlib
import json
import re
import shutil
import time
from datetime import UTC, datetime
from urllib.parse import urlsplit

import pyarrow as pa
import pyarrow.parquet as pq
from bs4 import BeautifulSoup, SoupStrainer

from fox_news_transcripts.scrape import SCHEMA, frame, parse, read
from fox_news_transcripts.sources import STORIES, read_csv


def parse_capture(html):
    """Prefer publication time printed by Fox over capture and modification dates."""
    row = parse(html)
    if row["published"] is None:
        stamp = BeautifulSoup(
            html, "html.parser", parse_only=SoupStrainer("time")
        ).find("time")
        if stamp and (
            match := re.match(r"[A-Za-z]+ \d{1,2}, \d{4}\b", stamp.get_text(strip=True))
        ):
            row["published"] = (
                datetime.strptime(match[0], "%B %d, %Y").replace(tzinfo=UTC).date()
            )
    return row


def archived(paths):
    """Validate hashes, snapshot URL, prior live result and source path."""
    allowed = set(frame()) | set(paths)
    results = []
    for meta in sorted(CACHE.glob("*.json")):
        entry = json.loads(meta.read_text())
        path = entry["path"]
        if entry["status"] != 200:
            continue
        replay = replay_url(entry["lookup"]["archived_snapshots"]["closest"], path)
        if path not in allowed or not replay or entry["requested"] != replay:
            raise ValueError(f"Unverified snapshot {path}")
        live = read(path)
        if live["status"] not in {404, 410}:
            continue
        body = gzip.decompress(meta.with_suffix(".html.gz").read_bytes())
        if hashlib.sha256(body).hexdigest() != entry["sha256"]:
            raise ValueError(f"Changed snapshot {path}")
        results.append(
            {
                "url": path,
                "status": 200,
                "error": "",
                "final": replay,
                "fetched_at": entry["checked_at"],
                "sha256": entry["sha256"],
                **parse_capture(body),
            }
        )
    if len({r["url"] for r in results}) != len(results):
        raise ValueError("Repeated Wayback paths")
    pq.write_table(
        pa.Table.from_pylist(results, schema=SCHEMA), STORIES / "replays.parquet"
    )
    return {r["url"]: r for r in results}


CACHE = STORIES / "wayback"


def replay_url(closest, path):
    """Accept only a successful archive capture for the exact Fox path."""
    stamp = closest.get("timestamp", "")
    url = urlsplit(closest.get("url", ""))
    if (
        not closest.get("available")
        or str(closest.get("status")) != "200"
        or not re.fullmatch(r"[0-9]{14}", stamp)
        or url.hostname != "web.archive.org"
    ):
        return None
    match = re.fullmatch(
        r"/web/"
        + stamp
        + r"/(https?://(?:www\.)?foxnews\.com"
        + re.escape(path)
        + r"/?)",
        url.path,
    )
    if match:
        return f"https://web.archive.org/web/{stamp}id_/{match[1]}"
    return None


def save(dest, data):
    """Commit only complete checkpoints."""
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(dest)


LOOKUP_SECONDS = 5

REPLAY_SECONDS = 35

COOLDOWN = 1800

MIN_FREE_BYTES = 512 * 1024**2


def client(interval):
    """Share the package limiter across every request, including its retries."""
    from wayback import RateLimit, WaybackSession

    limit = RateLimit(1 / interval)
    return WaybackSession(
        retries=2,
        backoff=30,
        timeout=60,
        user_agent=(
            "notnews/fox-news-transcripts "
            "(+https://github.com/notnews/fox_news_transcripts)"
        ),
        search_calls_per_second=limit,
        memento_calls_per_second=limit,
    )


def request(session, url, **kwargs):
    """Persist a server pause across process restarts. Never loop on a 429."""
    from wayback.exceptions import RateLimitError

    if shutil.disk_usage(CACHE.parent).free < MIN_FREE_BYTES:
        raise RuntimeError("Archive paused. Keep at least 512 MiB free for recovery.")
    try:
        response = session.get(url, allow_redirects=False, **kwargs)
    except RateLimitError as exc:
        pause(exc.response, exc.retry_after)
        raise
    if response.status_code in {401, 403, 406, 429, 503}:
        pause(response, session.get_retry_delay(0, response))
        response.raise_for_status()
    return response


def pause(response, delay):
    """Keep a longer server deadline even if the user restarts the command."""
    deadline = time.time() + max(COOLDOWN, delay or 0)
    save(
        CACHE / "pause",
        json.dumps(
            {
                "status": response.status_code,
                "until": deadline,
                "retry_after": response.headers.get("Retry-After"),
            }
        ).encode(),
    )


def check_pause():
    """Refuse to run before the saved deadline, without touching the network."""
    path = CACHE / "pause"
    if path.exists():
        until = json.loads(path.read_text())["until"]
        if until > time.time():
            raise RuntimeError(
                f"Archive paused until {datetime.fromtimestamp(until, UTC)}"
            )


def discover(session, path):
    """Checkpoint the published availability result before any replay."""
    dest = CACHE / (path.replace("/", "_") + ".json")
    row = json.loads(dest.read_text()) if dest.exists() else {}
    if row.get("status") in {200, 404, "unlisted", "review"}:
        return None
    if "lookup" not in row:
        response = request(
            session,
            "https://archive.org/wayback/available",
            params={"url": "https://www.foxnews.com" + path},
        )
        response.raise_for_status()
        info = response.json()
        if not isinstance(info.get("archived_snapshots"), dict):
            raise ValueError(f"Unexpected availability data for {path}")
        row = {"path": path, "lookup": info, "lookup_at": datetime.now(UTC).isoformat()}
    closest = row["lookup"]["archived_snapshots"].get("closest", {})
    replay = replay_url(closest, path)
    row.update(
        requested=replay,
        status="pending" if replay else ("review" if closest else "unlisted"),
    )
    save(dest, json.dumps(row).encode())
    return dest if replay else None


def playback(session, dest):
    """Only request the exact original capture identified by discovery."""
    row = json.loads(dest.read_text())
    response = request(session, row["requested"])
    row.update(
        status=response.status_code,
        checked_at=datetime.now(UTC).isoformat(),
        location=response.headers.get("Location"),
        sha256=hashlib.sha256(response.content).hexdigest(),
    )
    if response.status_code == 200:
        if not response.content:
            raise ValueError(f"Empty replay for {row['path']}")
        save(dest.with_suffix(".html.gz"), gzip.compress(response.content))
    save(dest, json.dumps(row).encode())


def main():
    """Complete lookups first so a replay pause cannot erase discovery progress."""
    CACHE.mkdir(exist_ok=True)
    with (CACHE / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_pause()
        paths = frame() + [x["path"] for x in read_csv(STORIES / "frame.csv")]
        pending = []
        with client(LOOKUP_SECONDS) as lookup:
            for path in paths:
                if read(path)["status"] in {404, 410}:
                    dest = discover(lookup, path)
                    if dest:
                        pending.append(dest)
        with client(REPLAY_SECONDS) as replay:
            for dest in pending:
                playback(replay, dest)


if __name__ == "__main__":
    main()
