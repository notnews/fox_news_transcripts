"""Fetch transcript pages listed in a URL file and append parsed records to JSONL.

Raw HTML is kept gzipped under ``--html-dir`` so the corpus can be re-parsed
without refetching. JSONL is the checkpoint: append-only and flushed per row,
so an interrupted run resumes by skipping URLs already present.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import logging
import re
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import pyarrow as pa
import pyarrow.parquet as pq
import requests
import scrapelib
from bs4 import BeautifulSoup, SoupStrainer
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from fox_news_transcripts import __version__
from fox_news_transcripts.classify import classify
from fox_news_transcripts.discover import load_seen_urls
from fox_news_transcripts.parsers import kind_from_url, parse_transcript
from fox_news_transcripts.sources import RECOVERY as OUT

if TYPE_CHECKING:
    from pathlib import Path

log = logging.getLogger(__name__)


@dataclass(slots=True)
class ScrapeSummary:
    """Counts reported at the end of a run."""

    urls: int = 0
    written: int = 0
    skipped: int = 0
    empty_text: int = 0
    failed: list[str] = field(default_factory=list)


def make_session(
    requests_per_minute: int, retries: int, timeout: float
) -> scrapelib.Scraper:
    """Rate-limited, retrying session. Fox serves a 403 to non-browser agents."""
    session = scrapelib.Scraper(
        requests_per_minute=requests_per_minute,
        retry_attempts=retries,
        retry_wait_seconds=10,
    )
    session.timeout = timeout
    session.headers["User-Agent"] = (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/128.0 Safari/537.36 "
        f"fox-news-transcripts/{__version__}"
    )
    return session


def scrape(
    urls_file: Path,
    out: Path,
    html_dir: Path,
    *,
    requests_per_minute: int = 60,
    retries: int = 3,
    timeout: float = 30.0,
    include_stories: bool = False,
    limit: int | None = None,
    session: scrapelib.Scraper | None = None,
) -> ScrapeSummary:
    """Fetch every URL in ``urls_file`` not already in ``out``."""
    session = session or make_session(requests_per_minute, retries, timeout)
    seen = load_seen_urls(out)
    summary = ScrapeSummary()
    if seen:
        log.info("resuming: %d transcripts already in %s", len(seen), out)
    out.parent.mkdir(parents=True, exist_ok=True)
    html_dir.mkdir(parents=True, exist_ok=True)

    with urls_file.open(encoding="utf-8") as handle:
        urls = [json.loads(line)["url"] for line in handle if line.strip()]
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")

    with out.open("a", encoding="utf-8") as handle:
        for url in urls:
            summary.urls += 1
            if url in seen:
                summary.skipped += 1
                continue
            parsed = urlsplit(url)
            story = include_stories and parsed.path.startswith("/story/")
            if parsed.hostname not in {"www.foxnews.com", "foxnews.com"} or (
                kind_from_url(url) != "transcript" and not story
            ):
                summary.skipped += 1
                continue
            if limit is not None and summary.written + len(summary.failed) >= limit:
                break
            try:
                response = session.get(url)
                html, source_url = response.text, response.url
                transcript = parse_transcript(html, url, datetime.now(UTC))
                if not transcript.text:
                    raise ValueError("empty or unrecognized transcript page")
            except (
                requests.RequestException,
                scrapelib.HTTPError,
                OSError,
                ValueError,
            ):
                log.exception("failed: %s", url)
                summary.failed.append(url)
                continue
            # /story/ and /transcript/ can share a slug and have different bodies.
            filename = hashlib.sha256(url.encode()).hexdigest() + ".html.gz"
            html_path = html_dir / filename
            part = html_path.with_suffix(".gz.part")
            with gzip.open(part, "wt", encoding="utf-8") as raw:
                raw.write(html)
            part.replace(html_path)
            record = transcript.to_record()
            record["html_file"] = filename
            record["from_wayback"] = False
            record["source_url"] = source_url
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            seen.add(url)
            summary.written += 1
            summary.empty_text += int(transcript.wordcount == 0)
    log.info(
        "done: %d urls, %d written, %d skipped, %d empty text, %d failed",
        summary.urls,
        summary.written,
        summary.skipped,
        summary.empty_text,
        len(summary.failed),
    )
    for url in summary.failed:
        log.warning("failed: %s", url)
    return summary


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


SCHEMA = pa.schema(
    [
        ("url", pa.string()),
        ("status", pa.int32()),
        ("error", pa.string()),
        ("final", pa.string()),
        ("fetched_at", pa.string()),
        ("sha256", pa.string()),
        ("canonical", pa.string()),
        ("published", pa.date32()),
        ("title", pa.string()),
        ("raw", pa.string()),
    ]
)


def parse(html):
    """Keep site-local publication date and distinguish it from broadcast date."""
    soup = BeautifulSoup(
        html, "html.parser", parse_only=SoupStrainer(["time", "h1", "link", "div"])
    )
    canonical = soup.select_one('link[rel="canonical"]')
    title = soup.find("h1")
    stamp = soup.select_one("time[datetime]")
    published = datetime.fromisoformat(stamp["datetime"]).date() if stamp else None
    paragraphs = [
        " ".join(p.get_text(" ", strip=True).split())
        for p in soup.select(".article-body p")
        if not p.find_parent(class_="caption")
    ]
    return {
        "canonical": canonical.get("href") if canonical else None,
        "title": title.get_text(" ", strip=True) if title else None,
        "published": published,
        "raw": "\n".join(filter(None, paragraphs)),
    }


def classify_saved(checkpoint_file: Path, html_dir: Path, output: Path) -> None:
    """Screen the original HTML because parsed JSONL can omit the date notice."""
    if checkpoint_file.resolve() == output.resolve():
        raise ValueError("Choose an output separate from the checkpoint")
    rows = []
    seen = set()
    with checkpoint_file.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            url = item["url"]
            path = urlsplit(url).path
            if path in seen:
                raise ValueError(f"Repeated Fox path: {path}")
            seen.add(path)
            filename = hashlib.sha256(url.encode()).hexdigest() + ".html.gz"
            if item.get("html_file") != filename:
                raise ValueError(f"Missing or inconsistent capture reference: {url}")
            with gzip.open(html_dir / filename, "rb") as raw:
                html = raw.read()
            page = {
                **parse(html.decode("utf-8")),
                "url": path,
                "status": 200,
                "sha256": hashlib.sha256(html).hexdigest(),
            }
            rows.append(classify(page))
    if not rows:
        raise ValueError("No saved pages")
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".parquet.part")
    pq.write_table(pa.Table.from_pylist(rows), temp)
    temp.replace(output)
