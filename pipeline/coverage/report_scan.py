"""Measure Fox Report coverage within saved website pages independently of tags."""

import csv
import gzip
import re
from collections import Counter, defaultdict

import pyarrow.parquet as pq

from pipeline.baseline.pile import ROOT
from pipeline.baseline.shows import identify, report_source
from pipeline.coverage.extended_days import LABELS
from pipeline.recovery.classify_recovery import notice_info
from pipeline.recovery.recovery_results import write_csv
from pipeline.recovery.show_search import DIR
from pipeline.recovery.sitemap_scan import OUT, SCAN, STORIES

REPORT = re.compile(r"\bfox[\s-]+report\b", re.IGNORECASE)


def sources():
    """Keep one body per URL, preferring the original page to a later retry."""
    seen = set()
    files = [
        ROOT / f"{name}.parquet" for name in ("transcripts", "additional", "recaps")
    ]
    files.extend(folder / "sources.parquet" for folder in (OUT, STORIES, DIR, SCAN))
    files.append(STORIES / "replays.parquet")
    for file in files:
        if not file.exists() and file.parent == SCAN:
            continue
        for batch in pq.ParquetFile(file).iter_batches(128):
            for r in batch.to_pylist():
                body = r.get("raw") or r.get("text")
                url = r["url"]
                if not body or url in seen:
                    continue
                seen.add(url)
                prefix = r.get("prefix") or ""
                intro = prefix or body[:650]
                yield {
                    "source": str(file),
                    "url": url,
                    "body": body,
                    "air_date": str(r.get("air_date") or notice_info(intro)[1] or ""),
                    "published": str(r["published"] or "")[:10],
                    "intro": intro,
                    "tag": r.get("tag") or "",
                }


def scan():
    """Audit direct notices and review wider text hits separately."""
    found = []
    counts = Counter()
    with gzip.open(SCAN / "openings.csv.gz", "wt") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["url", "source", "published", "air_date"],
            extrasaction="ignore",
        )
        w.writeheader()
        for r in sources():
            intro = r["intro"]
            show, day = notice_info(intro)
            if not r["air_date"] and day:
                r["air_date"] = str(day)
            w.writerow(r)
            counts[r["source"]] += 1
            opening = " ".join(intro.split())
            direct = report_source(opening) or show == "fox-report"
            hit = REPORT.search(r["body"])
            if (
                direct
                or hit
                or REPORT.search(opening + " " + r["url"] + " " + r["tag"])
            ):
                found.append(
                    {
                        "url": r["url"],
                        "source": r["source"],
                        "published": r["published"],
                        "air_date": r["air_date"],
                        "show": identify(opening) or show,
                        "attribution": int(direct),
                        "opening": opening[:230],
                        "mention": (
                            r["body"][max(0, hit.start() - 65) : hit.end() + 65]
                            if hit
                            else ""
                        ),
                    }
                )
    write_csv("mentions.csv", found, SCAN)
    write_csv(
        "universe.csv", [{"source": k, "pages": n} for k, n in counts.items()], SCAN
    )


def people():
    """Crosswalk Stanford video IDs to local dates and observed screen time."""
    records = {
        r["identifier"]: r
        for r in pq.read_table(ROOT / "recordings.parquet").to_pylist()
        if LABELS.get(r["show"]) == "fox-report"
    }
    with gzip.open(OUT.parent / "videos.csv.gz", "rt") as f:
        keys = {r["id"]: r["name"] for r in csv.DictReader(f) if r["name"] in records}
    if set(keys.values()) != set(records):
        raise ValueError("Unmatched recording")
    totals = defaultdict(Counter)
    with gzip.open(SCAN / "people.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            key = r["video_id"]
            if key not in keys:
                continue
            name = keys[key]
            if r["archive_id"] != name:
                raise ValueError(name)
            totals[name][r["people"]] += float(r["screentime"])
    rows = []
    for name, r in records.items():
        c = totals[name]
        person, seconds = c.most_common(1)[0] if c else ("", None)
        rows.append(
            {
                "identifier": name,
                "date": r["date_eastern"],
                "time_et": r["time_eastern"],
                "label": r["show"],
                "top_person": person,
                "seconds": seconds,
                "smith": c["shepard smith"] if c else None,
                "scott": c["jon scott"] if c else None,
            }
        )
    write_csv("report_people.csv", rows, SCAN)


if __name__ == "__main__":
    scan()
    people()
