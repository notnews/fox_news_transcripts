"""Check explicit legacy show tags, independent of the category seed."""

import csv
import gzip
import json
import re
import shutil
import sys
import time
from urllib.parse import urlsplit

import requests

from pipeline.baseline.pile import ROOT
from pipeline.coverage.selection import file_hash
from pipeline.history.interviews import OUT
from pipeline.recovery.fetch_recovery import PAUSED, checkpoint, fetch, read

DIR = OUT / "shows"
TAGS = (
    "kelly-file",
    "kelly-file/transcript",
    "glenn-beck",
    "glenn-beck/transcript",
    "fox-news-watch",
    "fox-news-watch/transcript",
    "fox-report",
    "fox-report/transcript",
)
API = "https://www.foxnews.com/api/article-search"


def available():
    """Leave space for checkpoints and the offline rebuild."""
    if shutil.disk_usage(OUT).free < 512 * 1024**2:
        raise RuntimeError("Less than 512 MiB free")


def search():
    """Keep complete response pages including the terminal empty array."""
    DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    with requests.Session() as session:
        for tag in TAGS:
            seen = set()
            for start in range(0, 10000, 30):
                f = OUT / (tag.replace("/", "-") + f"-{start}.json")
                if not f.exists():
                    available()
                    time.sleep(3)
                    response = session.get(
                        API,
                        params={
                            "searchBy": "tags",
                            "values": "fox-news/shows/" + tag,
                            "size": 30,
                            "from": start,
                        },
                        timeout=40,
                    )
                    response.raise_for_status()
                    if not isinstance(response.json(), list):
                        raise ValueError(tag)
                    tmp = f.with_suffix(".part")
                    tmp.write_bytes(response.content)
                    tmp.replace(f)
                items = json.loads(f.read_text())
                signature = tuple(x["url"] for x in items)
                if not items:
                    break
                if signature in seen:
                    raise ValueError("Repeated result page")
                seen.add(signature)
                sha = file_hash(f)
                for x in items:
                    url = urlsplit(x["url"])
                    if url.hostname not in (
                        None,
                        "www.foxnews.com",
                        "video.foxnews.com",
                    ):
                        raise ValueError(url.hostname)
                    rows.append(
                        [tag, start, sha, x["url"], url.path, x["publicationDate"]]
                    )
            else:
                raise ValueError("Tag search reached cap")
    with (DIR / "queries.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["tag", "offset", "sha256", "url", "path", "published"])
        w.writerows(rows)


def paths():
    """Exclude previously discovered paths before making page requests."""
    with gzip.open(ROOT / "manifest.csv.gz", "rt") as f:
        known = {r["url"] for r in csv.DictReader(f)}
    with (DIR / "queries.csv").open() as f:
        discovered = {
            r["path"]
            for r in csv.DictReader(f)
            if re.fullmatch("/transcript/[a-z0-9-]+", r["path"])
        }
    return sorted(discovered - known)


def collect():
    """Fetch only uncached pages, serially."""
    for path in paths():
        if checkpoint(path).exists() and read(path)["status"] in (200, 404, 410):
            continue
        available()
        time.sleep(3)
        fetch(path)
        if PAUSED.is_set() or read(path)["status"] not in (200, 404, 410):
            raise RuntimeError(f"Stopped at {path}")


if __name__ == "__main__":
    {"search": search, "collect": collect}[sys.argv[1]]()
