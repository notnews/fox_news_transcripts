"""Audit delayed Fox postings without substituting a posted date for airtime."""

import csv
import gzip
import re
from collections import defaultdict
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.baseline.caption_matches import grams
from pipeline.coverage.report_matches import local_time
from pipeline.recovery.fetch_recovery import read
from pipeline.recovery.recovery_results import read_csv, write_csv
from pipeline.recovery.sitemap_scan import SCAN

BATCH = {"2012-04-05", "2012-04-19", "2012-05-31"}
EAST = ZoneInfo("America/New_York")


def metadata(raw, html):
    """Check video upload, copyright and transcript notice separately."""
    uploads = {
        str(datetime.fromisoformat(t).astimezone(EAST).date())
        for t in re.findall(r'"uploadDate":"([0-9T:Z+-]+)"', html)
        if t.endswith("Z") or re.search(r"[+-]\d\d:\d\d$", t)
    }
    years = set(re.findall(r"(?i)copyright (20\d\d)", raw))
    return "|".join(sorted(uploads)), "|".join(sorted(years))


def score(text, scores):
    """Search nearby evening broadcasts for the same text and a placebo week."""
    phrases = grams(text)
    same = max((n for n, d in scores if not d), default=None)
    other = max((n for n, d in scores if d), default=None)
    best = max(scores, default=(0, None))
    return {
        "phrases": len(phrases),
        "same": same,
        "other": other,
        "best_lag": best[1],
        "comparisons": len({d for _, d in scores}),
    }


def check(record):
    """Separate stronger broadcast evidence from website-only evidence."""
    if record["overlaps"]:
        return "overlap"
    day = record["air_date"]
    if (
        not day
        or record["show"] != "special-report"
        or record["published"] not in BATCH
    ):
        return "other_review"
    if date.fromisoformat(day).weekday() >= 5:
        return "weekend_review"
    threshold = max(100, 0.2 * record["phrases"])
    same = record["same"] or 0
    other = record["other"] or 0
    if other >= threshold:
        return "nearby_review"
    if same >= threshold and record["other"] is not None:
        return "caption_supported"
    if record["upload"] == day:
        return "video_date_only"
    if record["upload"]:
        return "upload_review"
    if record["copyright"] == day[:4]:
        return "year_only"
    return "unconfirmed"


def compare(rows):
    """Scan all Fox 6 p.m. starts including competing program labels."""
    targets = defaultdict(list)
    for row in rows:
        if row["air_date"] and row["notice_show"] == "special-report":
            for lag in (0, -1, 1, -7, 7):
                targets[row["air_date"] + timedelta(days=lag)].append((row, lag))
    scores = defaultdict(list)
    ids = defaultdict(set)
    csv.field_size_limit(32 * 1024**2)
    with gzip.open(SCAN / "network_2014.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            t = local_time(r["identifier"])
            if t.hour != 18 or t.date() not in targets or not r["text"].strip():
                continue
            phrases = grams(r["text"])
            if len(phrases) < 100:
                continue
            for row, lag in targets[t.date()]:
                url = row["url"]
                if not lag:
                    ids[url].add(r["identifier"])
                scores[url].append((len(grams(row["text"]) & phrases), lag))
    return scores, ids


def main():
    """Produce all decisions, preserving the original 30-day screen."""
    table = pq.read_table(SCAN / "date_review.parquet")
    rows = table.to_pylist()
    decisions = {r["url"]: r for r in read_csv(SCAN / "decisions.csv")}
    old = {r["url"]: r for r in read_csv(SCAN / "page_links.csv")}
    sources = {
        r["url"]: r["raw"]
        for r in pq.read_table(
            SCAN / "sources.parquet", columns=["url", "raw"]
        ).to_pylist()
    }
    scores, ids = compare(rows)
    evidence = []
    selected = []
    known = {r["text_id"] for r in old.values()}
    for row in rows:
        url = row["url"]
        d = decisions[url]
        source = read(url)
        if source["sha256"] != row["sha256"] or d["decision"] != "date_review":
            raise ValueError(url)
        video, year = metadata(sources[url], source["html"])
        item = {
            k: d[k]
            for k in [
                "url",
                "show",
                "air_date",
                "published",
                "lag",
                "overlaps",
                "words",
            ]
        }
        item.update(
            upload=video,
            copyright=year,
            identifiers="|".join(sorted(ids[url])),
            same_date_copy=int(
                bool(d["air_date"])
                and any(
                    old.get(u, {}).get("date") == d["air_date"]
                    for u in d["overlaps"].split("|")
                )
            ),
            **score(row["text"], scores[url]),
        )
        item["result"] = check(item)
        if item["result"] == "caption_supported":
            if row["text_id"] in known or url in old:
                raise ValueError(url)
            known.add(row["text_id"])
            selected.append(row)
        evidence.append(item)
    write_csv("date_evidence.csv", evidence, SCAN)
    pq.write_table(
        pa.Table.from_pylist(selected, schema=table.schema),
        SCAN / "caption_supported.parquet",
    )


if __name__ == "__main__":
    main()
