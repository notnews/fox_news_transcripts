"""Inventory all Fox article sitemap shards, reusing the frozen historical set."""

import ast
import csv
import gzip
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from urllib.parse import urlsplit

import pyarrow.parquet as pq
import requests
from defusedxml import ElementTree

from pipeline.baseline.pile import ROOT
from pipeline.recovery.fetch_recovery import checkpoint, fetch, read
from pipeline.recovery.recovery import OUT
from pipeline.recovery.recovery_results import read_csv, write_csv
from pipeline.recovery.show_search import DIR, available
from pipeline.recovery.story_frame import STORIES

SCAN = DIR / "scan"
INDEX = "https://www.foxnews.com/sitemap.xml"


def download(session, url, dest):
    """Use serial, atomic checkpoints. Stop on a server error."""
    if dest.exists():
        return gzip.decompress(dest.read_bytes())
    available()
    time.sleep(3)
    r = session.get(url, timeout=60)
    r.raise_for_status()
    ElementTree.fromstring(r.content)
    temp = dest.with_suffix(".part")
    temp.write_bytes(gzip.compress(r.content))
    temp.replace(dest)
    return r.content


def links(payload):
    """Exclude images and alternate links."""
    return [x.text for x in ElementTree.fromstring(payload).findall("./{*}*/{*}loc")]


def scan():
    """Query only shards missing from the initial recovery cache."""
    SCAN.mkdir(exist_ok=True, parents=True)
    with requests.Session() as session:
        index = download(session, INDEX, SCAN / "index.xml.gz")
        pages = {}
        for url in links(index):
            if m := re.fullmatch(
                re.escape(INDEX) + r"\?type=articles(?:&page=(\d+))?", url
            ):
                key = int(m[1] or 0)
                if key in pages:
                    raise ValueError(url)
                pages[key] = url
        if not pages:
            raise ValueError("No article shards")
        for i, url in sorted(pages.items(), reverse=True):
            if not (OUT / f"{i}.xml").exists():
                download(session, url, SCAN / f"{i}.xml.gz")


def tags():
    """Audit cached transcript categories absent from the original API category list."""
    with requests.Session() as session:
        urls = links(
            download(session, INDEX + "?type=categories", SCAN / "categories.xml.gz")
        )
    with gzip.open(ROOT / "manifest.csv.gz", "rt") as f:
        known = {
            ast.literal_eval(r["category"]).get("url", "")
            for r in csv.DictReader(f)
            if r["category"].startswith("{")
        }
    tags = {
        urlsplit(u).path.split("/shows/")[-1]
        for u in urls
        if "/category/shows/" in u
        and "transcript" in u
        and urlsplit(u).path not in known
    }
    tags.add("fox-report-weekend/transcript")
    rows = []
    # The site excludes article-search in robots.txt. Only read archived samples.
    for tag in sorted(tags):
        dest = SCAN / (tag.replace("/", "-") + "-0.json")
        if dest.exists():
            rows.extend(
                {"tag": tag, "path": urlsplit(item["url"]).path}
                for item in json.loads(dest.read_text())
            )
    with (SCAN / "queries.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=["tag", "path"])
        writer.writeheader()
        writer.writerows(rows)


def inventory():
    """Compare transcript URLs with prior retrieval routes by exact path."""
    with gzip.open(ROOT / "manifest.csv.gz", "rt") as f:
        prior = {r["url"] for r in csv.DictReader(f)}
    prior.update(r["url"] for r in read_csv(STORIES / "retrieval.csv"))
    prior.update(r["url"] for r in read_csv(DIR / "decisions.csv"))
    pages = []
    urls = defaultdict(set)
    for url in links(gzip.decompress((SCAN / "index.xml.gz").read_bytes())):
        m = re.fullmatch(re.escape(INDEX) + r"\?type=articles(?:&page=(\d+))?", url)
        if not m:
            continue
        i = int(m[1] or 0)
        f = OUT / f"{i}.xml"
        if f.exists():
            payload = f.read_bytes()
        else:
            f = SCAN / f"{i}.xml.gz"
            payload = gzip.decompress(f.read_bytes())
        entries = links(payload)
        pages.append(
            {
                "page": i,
                "url": url,
                "entries": len(entries),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "saved": datetime.fromtimestamp(f.stat().st_mtime, UTC).isoformat(),
            }
        )
        for link in entries:
            u = urlsplit(link)
            if u.hostname == "www.foxnews.com" and u.path.startswith("/transcript/"):
                urls[u.path].add(i)
    for row in read_csv(SCAN / "queries.csv"):
        if row["path"].startswith("/transcript/"):
            urls[row["path"]].add("tag:" + row["tag"])
    with gzip.open(ROOT / "manifest.csv.gz", "rt") as f:
        failed = {
            r["url"]
            for r in csv.DictReader(f)
            if r["outcome"] in ("missing", "empty")
            and r["url"].startswith("/transcript/")
        }
    for f in ["transcripts", "additional", "recaps"]:
        failed.difference_update(
            pq.read_table(ROOT / (f + ".parquet"), columns=["url"])["url"].to_pylist()
        )
    for p in failed:
        urls[p].add("missing_body")
    prior -= failed
    write_csv("sources.csv", pages, SCAN)
    write_csv(
        "inventory.csv",
        [
            {
                "path": p,
                "pages": "|".join(sorted(map(str, ids))),
                "previous": int(p in prior),
            }
            for p, ids in sorted(urls.items())
        ],
        SCAN,
    )


def paths():
    """Exclude malformed paths and known URLs."""
    return [
        r["path"]
        for r in read_csv(SCAN / "inventory.csv")
        if r["previous"] == "0"
        and re.fullmatch(r"/transcript/(?:[a-z0-9-]|%e2%80%8b)+", r["path"])
    ]


def collect():
    """Fetch missing paths once."""
    for p in sorted(paths(), key=lambda path: hashlib.sha256(path.encode()).digest()):
        if checkpoint(p).exists() and read(p)["status"] in {200, 404, 410}:
            continue
        time.sleep(2)
        for _ in range(20):
            try:
                available()
                break
            except RuntimeError:
                time.sleep(60)
        else:
            available()
        fetch(p)
        if read(p)["status"] not in {200, 404, 410}:
            raise RuntimeError(p)


if __name__ == "__main__":
    {"scan": scan, "tags": tags, "inventory": inventory, "collect": collect}[
        sys.argv[1]
    ]()
