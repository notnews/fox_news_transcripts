"""Discover candidates in Fox search results and historical sitemaps.

``https://www.foxnews.com/api/article-search`` pages through a category or a
tag ten to thirty results at a time. The transcript category alone stops at
around ten thousand results, so the 2025 collection also walked every
``fox-news/shows/<show>/transcript`` tag it saw in the category results. Tag
queries return video pages as well as transcripts; the record keeps the API's
``category`` so a caller can filter.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

    import scrapelib

import csv
import gzip
import hashlib
import re
from collections import defaultdict
from urllib.parse import urlsplit

from bs4 import BeautifulSoup

from fox_news_transcripts.clean import clean
from fox_news_transcripts.sources import RECOVERY as OUT
from fox_news_transcripts.sources import file_hash

log = logging.getLogger(__name__)

API_URL = "https://www.foxnews.com/api/article-search"
TRANSCRIPT_CATEGORY = "fox-news/transcript"


def prepare_checkpoint(path: Path) -> None:
    """Keep complete rows and discard an incomplete, unterminated final record."""
    if not path.exists() or not path.stat().st_size:
        return
    with path.open("r+b") as handle:
        end = handle.seek(0, 2)
        handle.seek(end - 1)
        if handle.read(1) == b"\n":
            return
        start = end
        while start:
            lower = max(0, start - 8192)
            handle.seek(lower)
            chunk = handle.read(start - lower)
            newline = chunk.rfind(b"\n")
            if newline >= 0:
                start = lower + newline + 1
                break
            start = lower
        handle.seek(start)
        tail = handle.read()
        try:
            json.loads(tail)
        except (json.JSONDecodeError, UnicodeDecodeError):
            handle.truncate(start)
            log.warning("discarded incomplete final checkpoint record in %s", path)
        else:
            handle.seek(0, 2)
            handle.write(b"\n")


def load_seen_urls(path: Path) -> set[str]:
    """URLs already present in a JSONL file, if it exists."""
    if not path.exists():
        return set()
    prepare_checkpoint(path)
    with path.open(encoding="utf-8") as handle:
        return {json.loads(line)["url"] for line in handle if line.strip()}


def absolute_url(url: str) -> str:
    """The API has returned both absolute URLs and bare paths over the years."""
    if url.startswith(("http://", "https://")):
        return url
    return "https://www.foxnews.com/" + url.lstrip("/")


def to_record(item: dict[str, Any], query: str, fetched_at: str) -> dict[str, Any]:
    """Keep the API fields that matter and record which query found the item."""
    category = item.get("category") or {}
    return {
        "url": absolute_url(item["url"]),
        "article_id": item.get("articleId"),
        "title": item.get("title"),
        "description": item.get("description"),
        "published_at": item.get("publicationDate"),
        "last_published_at": item.get("lastPublishedDate"),
        "category": category.get("name"),
        "category_url": category.get("url"),
        "query": query,
        "fetched_at": fetched_at,
    }


def iter_query(
    session: scrapelib.Scraper,
    search_by: str,
    value: str,
    *,
    page_size: int = 30,
    max_pages: int | None = None,
):
    """Yield one category or tag query until its results are exhausted."""
    if page_size < 1 or (max_pages is not None and max_pages < 1):
        raise ValueError("page size and max pages must be positive")
    start = 0
    pages = 0
    seen_pages = set()
    while max_pages is None or pages < max_pages:
        params = {
            "searchBy": search_by,
            "values": value,
            "size": page_size,
            "from": start,
        }
        items = session.get(API_URL, params=params).json()
        if not isinstance(items, list):
            raise ValueError("expected article-search result array")
        if not items:
            return
        signature = tuple(item["url"] for item in items)
        if signature in seen_pages:
            raise ValueError("article-search repeated a page")
        seen_pages.add(signature)
        yield from items
        start += page_size
        pages += 1


def show_tags(items: list[dict[str, Any]]) -> list[str]:
    """Extract transcript show tags from category results."""
    tags: dict[str, None] = {}
    for item in items:
        url = (item.get("category") or {}).get("url") or ""
        if "/category/shows/" in url:
            tags["fox-news" + url.split("/category", 1)[1]] = None
    return list(tags)


def discover(
    session: scrapelib.Scraper,
    out: Path,
    *,
    page_size: int = 30,
    max_pages: int | None = None,
    include_shows: bool = True,
) -> dict[str, int]:
    """Append newly seen URLs to ``out`` and return counts per query."""
    seen = load_seen_urls(out)
    fetched_at = datetime.now(UTC).isoformat()
    counts: dict[str, int] = {}
    out.parent.mkdir(parents=True, exist_ok=True)

    def run(search_by: str, value: str) -> list[dict[str, Any]]:
        items = iter_query(
            session, search_by, value, page_size=page_size, max_pages=max_pages
        )
        new = 0
        observed = []
        with out.open("a", encoding="utf-8") as handle:
            for item in items:
                observed.append(item)
                record = to_record(item, f"{search_by}:{value}", fetched_at)
                if record["url"] in seen:
                    continue
                seen.add(record["url"])
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                new += 1
        counts[value] = new
        log.info("%s: %d items, %d new", value, len(observed), new)
        return observed

    category_items = run("categories", TRANSCRIPT_CATEGORY)
    if include_shows:
        for tag in show_tags(category_items):
            run("tags", tag)
    return counts


EXAMPLES = {
    ("hannity-colmes", "2003-07-08"): "a-heated-debate",
    ("hannity-colmes", "2003-07-09"): "balancing-the-books",
    (
        "fox-news-sunday",
        "2003-06-08",
    ): "transcript-colin-powell-talks-wmd-on-fox-news-sunday",
    ("fox-news-sunday", "2003-04-13"): "transcript-gen-tommy-franks-on-fox-news-sunday",
}

FOX = "https://www.foxnews.com/"

PAGES = range(204, 270)


def inventory():
    """Count each URL once and retain every source page for provenance."""
    with gzip.open("data/pile/manifest.csv.gz", "rt") as f:
        known = {r["url"] for r in csv.DictReader(f)}
    slugs = {x.rsplit("/", 1)[-1] for x in known}
    sources = defaultdict(set)
    with (OUT / "sources.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["sitemap", "sha256", "entries"])
        for page in PAGES:
            path = OUT / f"{page}.xml"
            urls = re.findall(r"<loc>([^<]+)</loc>", path.read_text())
            if not urls:
                raise ValueError(f"Empty sitemap {page}")
            writer.writerow(
                [
                    f"{FOX}sitemap.xml?type=articles&page={page}",
                    file_hash(path),
                    len(urls),
                ]
            )
            for url in urls:
                if url.startswith((FOX + "story/", FOX + "transcript/")):
                    sources[urlsplit(url).path].add(page)
    controls = {"/story/" + s for s in EXAMPLES.values()}
    with (OUT / "inventory.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["path", "pages", "known_url", "known_slug", "group", "control"]
        )
        for path, pages in sorted(sources.items()):
            slug = path.rsplit("/", 1)[-1]
            group = "other_story"
            if path.startswith("/transcript/"):
                group = "transcript_path"
            elif slug.startswith("transcript-"):
                group = "transcript_title"
            writer.writerow(
                [
                    path,
                    "|".join(map(str, sorted(pages))),
                    path in known,
                    slug in slugs,
                    group,
                    path in controls,
                ]
            )


def pilot():
    """Select by URL hash, independent of whether the body parses successfully."""
    with (OUT / "inventory.csv").open() as f:
        paths = [
            row["path"]
            for row in csv.DictReader(f)
            if row["known_slug"] == "False"
            and row["group"] == "transcript_title"
            and row["control"] == "False"
        ]
    return sorted(paths, key=lambda x: hashlib.sha256(x.encode()).digest())[:30]


def inspect():
    """Preserve the source notice, which the general website parser removes."""
    with (OUT / "pilot.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "sha256", "kind", "notice_date", "words", "opening"])
        for url in pilot():
            path = OUT / (url.split("/")[-1] + ".html")
            if not path.exists():
                writer.writerow([url, "", "missing", "", "", ""])
                continue
            soup = BeautifulSoup(path.read_bytes(), "html.parser")
            lines = [
                p.get_text(" ", strip=True) for p in soup.select(".article-body p")
            ]
            raw = "\n".join(lines)
            kind, body, _, _, day, _ = clean(raw, "story", "")
            writer.writerow(
                [url, file_hash(path), kind, day, len(body.split()), raw[:180]]
            )


SHOW = re.compile(
    r"(?:^|-)(?:fox-news-sunday|fns|hannity|colmes|oreilly|cavuto|greta|"
    r"fox-news-watch|big-story|beltway-boys|on-the-record|special-report|"
    r"your-world|journal-editorial-report)(?:-|$)"
)

FOLLOW_UP = re.compile(
    r"(?:^|-)(?:glenn-beck|all-star-panel|brit-hume|fox-all-stars|"
    r"john-gibson|shepard-smith|greg-gutfeld|geraldo-rivera|john-kasich|"
    r"fox-news-live|van-susteren|fox-friends|fox-and-friends|"
    r"interview-with|exclusive-interview|on-fnc|red-eye|studio-b)(?:-|$)"
)


def select(paths):
    """Sample first, allowing a random draw to be a targeted page too."""
    random = set(sorted(paths, key=lambda p: hashlib.sha256(p.encode()).digest())[:300])
    return [
        {
            "path": p,
            "random": p in random,
            "named": bool(SHOW.search(p[7:])),
            "follow_up": bool(FOLLOW_UP.search(p[7:])),
        }
        for p in sorted(paths)
        if p in random or SHOW.search(p[7:]) or FOLLOW_UP.search(p[7:])
    ]
