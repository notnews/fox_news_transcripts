"""Checkpoint the sitemap candidates without touching the published corpus."""

import csv
import gzip
import hashlib
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from pipeline.recovery.recovery import OUT

RAW = OUT / "raw"
LOCAL = threading.local()
PAUSED = threading.Event()


def frame():
    """Include both non-title controls, deduplicating the other two by path."""
    with (OUT / "inventory.csv").open() as f:
        paths = [
            r["path"]
            for r in csv.DictReader(f)
            if (r["known_slug"] == "False" and r["group"] != "other_story")
            or r["control"] == "True"
        ]
    if len(paths) != len(set(paths)) or not all(
        re.fullmatch("/(story|transcript)/[a-z0-9-]+", p) for p in paths
    ):
        raise ValueError("Invalid or duplicate candidate path")
    return sorted(paths, key=lambda p: hashlib.sha256(p.encode()).digest())


def checkpoint(path):
    """Keep path prefixes distinct even for identical slugs."""
    return RAW / (path[1:].replace("/", "_") + ".json.gz")


def read(path):
    """A partial or corrupted checkpoint cannot count as completion."""
    with gzip.open(checkpoint(path), "rt") as f:
        row = json.load(f)
    if (
        row["path"] != path
        or hashlib.sha256(row["html"].encode("utf-8", "surrogateescape")).hexdigest()
        != row["sha256"]
    ):
        raise ValueError(path)
    return row


def fetch(path):
    """Use per-thread connections, honoring Retry-After for throttled requests."""
    if PAUSED.is_set():
        return
    dest = checkpoint(path)
    if dest.exists() and read(path)["status"] in {200, 404, 410}:
        return
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
        retry = Retry(
            total=5,
            backoff_factor=2,
            status_forcelist=[429, 500, 502, 503, 504],
            raise_on_status=False,
        )
        LOCAL.session.mount("https://", HTTPAdapter(max_retries=retry))
    url = "https://www.foxnews.com" + path
    try:
        response = LOCAL.session.get(url, timeout=(10, 40))
        status, final = response.status_code, response.url
        html = response.content.decode("utf-8", "surrogateescape")
        error = ""
    except requests.RequestException as exc:
        status, final, html, error = 0, "", "", str(exc)
    row = {
        "path": path,
        "status": status,
        "final": final,
        "html": html,
        "error": error,
        "fetched_at": datetime.now(UTC).isoformat(),
        "sha256": hashlib.sha256(html.encode("utf-8", "surrogateescape")).hexdigest(),
    }
    if status in {401, 403, 406, 429}:
        PAUSED.set()
    if dest.exists():
        old = read(path)
        row["previous"] = [
            *old.get("previous", []),
            {k: old[k] for k in ("status", "fetched_at", "sha256")},
        ]
    tmp = dest.with_suffix(".part")
    with gzip.open(tmp, "wt") as f:
        json.dump(row, f)
    tmp.replace(dest)
    if status in {401, 403, 406, 429}:
        raise RuntimeError(f"HTTP {status} on {path}. Paused after checkpoint.")


if __name__ == "__main__":
    RAW.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, frame()))
