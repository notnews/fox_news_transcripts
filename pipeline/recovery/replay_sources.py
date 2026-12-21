"""Read matching archived captures only for pages missing on the live site."""

import gzip
import hashlib
import json
import re
from datetime import UTC, datetime

import pyarrow as pa
import pyarrow.parquet as pq
from bs4 import BeautifulSoup, SoupStrainer

from pipeline.recovery.extract_recovery import SCHEMA, parse
from pipeline.recovery.fetch_recovery import frame, read
from pipeline.recovery.story_frame import STORIES
from pipeline.recovery.wayback_recovery import CACHE, replay_url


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
