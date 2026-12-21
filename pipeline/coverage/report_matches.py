"""Crosswalk archived captions and search nearby pages for overlooked text."""

import csv
import gzip
import zlib
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

import pyarrow.parquet as pq

from pipeline.baseline.caption_matches import grams
from pipeline.baseline.pile import ROOT
from pipeline.coverage.report_scan import sources
from pipeline.recovery.recovery_results import write_csv
from pipeline.recovery.sitemap_scan import SCAN

NY = ZoneInfo("America/New_York")


def archival_label(name):
    """Use exact legacy series labels when the Stanford index has no row."""
    raw = " ".join(name.split("_")[3:]).lower().removeprefix("the ")
    if raw in {
        "fox report",
        "fox report with shepard smith",
        "fox report with jon scott",
        "fox report saturday",
        "fox report sunday",
        "fox report with julie banderas",
    }:
        return "fox-report"
    return {
        "kelly file": "the-kelly-file",
        "glenn beck": "glenn-beck",
        "fox news watch": "fox-news-watch",
    }.get(raw, "unmapped")


def local_time(name):
    """Convert the UTC recording identifier to Eastern civil time."""
    return (
        datetime.strptime(name.split("_", 1)[1][:15], "%Y%m%d_%H%M%S")
        .replace(tzinfo=UTC)
        .astimezone(NY)
    )


def crosswalk():
    """Count one recording once, flag conflicting captures separately."""
    videos = {
        r["identifier"]: r
        for r in pq.read_table(ROOT / "recordings.parquet").to_pylist()
    }
    index = {}
    csv.field_size_limit(32 * 1024**2)
    for file in sorted(SCAN.glob("captions_*.csv.gz")):
        with gzip.open(file, "rt") as f:
            for r in csv.DictReader(f):
                name = r["identifier"]
                dt = local_time(name)
                v = videos.get(name)
                if v and v["date_eastern"] != dt.date():
                    raise ValueError(name)
                if name not in index:
                    index[name] = {
                        "identifier": name,
                        "date": dt.date(),
                        "time_et": dt.time(),
                        "show": (
                            archival_label(name)
                            if r["show"] == "unmapped"
                            else r["show"]
                        ),
                        "stanford": int(bool(v)),
                        "words": 0,
                        "file": "",
                        "versions": 0,
                    }
                item = index[name]
                item["versions"] += 1
                if not item["file"] or item["words"] < int(r["words"]):
                    item.update(words=int(r["words"]), file=file.name)
    write_csv("cc_index.csv", list(index.values()), SCAN)
    return index


def compare(index):
    """Check every nonempty Fox Report recording against saved nearby pages."""
    expected = {
        r["date"] for r in index.values() if r["show"] == "fox-report" and r["words"]
    }
    by_day = defaultdict(set)
    for r in sources():
        for stamp in {r["air_date"], r["published"]} - {""}:
            day = datetime.fromisoformat(stamp).date()
            for lag in (-1, 0, 1):
                key = day + timedelta(days=lag)
                if key in expected:
                    by_day[key].add(r["url"])
    wanted = set().union(*by_day.values())
    docs = {
        r["url"]: zlib.compress(r["body"].encode(), 1)
        for r in sources()
        if r["url"] in wanted
    }

    @lru_cache(maxsize=64)
    def bag(url):
        return grams(zlib.decompress(docs[url]).decode())

    seen = set()
    rows = []
    hits = []
    for file in sorted(SCAN.glob("captions_*.csv.gz")):
        with gzip.open(file, "rt") as f:
            for r in csv.DictReader(f):
                row = index[r["identifier"]]
                if (
                    row["show"] != "fox-report"
                    or not row["words"]
                    or row["file"] != file.name
                    or int(r["words"]) != row["words"]
                ):
                    continue
                if row["identifier"] in seen:
                    continue
                seen.add(row["identifier"])
                captions = grams(r["text"])
                scores = []
                for url in by_day[row["date"]]:
                    if len(bag(url)) >= 100:
                        n = len(bag(url) & captions)
                        scores.append((n / len(bag(url)), n, url))
                for fraction, shared, url in sorted(scores, reverse=True):
                    if fraction < 0.2 or shared < 100:
                        continue
                    tokens = r["text"].split()
                    middle = " ".join(tokens[len(tokens) // 10 : 9 * len(tokens) // 10])
                    hits.append(
                        {
                            "identifier": row["identifier"],
                            "url": url,
                            "fraction": fraction,
                            "shared": shared,
                            "middle_shared": len(bag(url) & grams(middle)),
                            "opening": middle[:160],
                            "ending": r["text"][-160:],
                        }
                    )
                best = max(scores, default=(None, None, None))
                rows.append(
                    {
                        "identifier": row["identifier"],
                        "date": row["date"],
                        "n_pages": len(scores),
                        "best_fraction": best[0],
                        "shared": best[1],
                        "url": best[2],
                    }
                )
    write_csv("cc_matches.csv", rows, SCAN)
    with (SCAN / "cc_hits.csv").open("w") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "identifier",
                "url",
                "fraction",
                "shared",
                "middle_shared",
                "opening",
                "ending",
            ],
        )
        writer.writeheader()
        writer.writerows(hits)


if __name__ == "__main__":
    compare(crosswalk())
