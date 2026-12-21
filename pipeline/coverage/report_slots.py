"""Check a fixed sample of Fox Report recordings without using website coverage."""

import csv
import gzip
import hashlib
import sys
import time
from collections import defaultdict
from datetime import date

import pyarrow.parquet as pq
from archive_news_cc.fetch import fetch_details_html, make_session, write_atomic
from archive_news_cc.parse import parse_captions

from pipeline.baseline.caption_matches import grams
from pipeline.baseline.captions import path_for
from pipeline.baseline.pile import ROOT
from pipeline.coverage.extended_days import LABELS
from pipeline.coverage.selection import file_hash
from pipeline.recovery.recovery_results import write_csv
from pipeline.recovery.show_search import available
from pipeline.recovery.sitemap_scan import SCAN


def sample():
    """Choose one common-hour recording per year with a fixed hash rank."""
    by_year = defaultdict(list)
    for r in pq.read_table(ROOT / "recordings.parquet").to_pylist():
        if LABELS.get(r["show"]) == "fox-report" and r["time_eastern"][:2] in {
            "18",
            "19",
        }:
            name = r["identifier"]
            day = r["date_eastern"]
            by_year[day.year].append(
                (hashlib.sha256(name.encode()).hexdigest(), day, name)
            )
    return [
        (day, name) for _, day, name in sorted(min(group) for group in by_year.values())
    ]


def collect():
    """Read public details pages via the sister repository at most once per ID."""
    with make_session(timeout=45, retries=0) as session:
        for _, name in sample():
            path = path_for(name)
            if not path.exists():
                time.sleep(35)
                available()
                write_atomic(path, fetch_details_html(session, name), compress=True)


def compare():
    """Look for same-week excerpts under any program name."""
    pages = defaultdict(dict)
    with gzip.open(SCAN / "openings.csv.gz", "rt") as f:
        for r in csv.DictReader(f):
            for d in {r["published"], r["air_date"]} - {""}:
                pages[date.fromisoformat(d)][r["url"]] = r["source"]
    candidates = {}
    for day, name in sample():
        candidates[name] = {
            url for d in pages if abs((day - d).days) <= 3 for url in pages[d]
        }
    wanted = set().union(*candidates.values())
    from pipeline.coverage.report_scan import sources

    docs = {r["url"]: grams(r["body"]) for r in sources() if r["url"] in wanted}
    rows = []
    for day, name in sorted(sample()):
        path = path_for(name)
        text = parse_captions(gzip.decompress(path.read_bytes()))
        phrases = grams(text)
        scores = []
        for url in candidates[name]:
            q = docs[url]
            if len(q) >= 100 and phrases:
                n = len(q & phrases)
                scores.append((n / len(q), n, url))
        best = max(scores, default=(None, None, None))
        rows.append(
            {
                "date": day,
                "identifier": name,
                "sha256": file_hash(path),
                "caption_words": len(text.split()),
                "candidates": len(candidates[name]),
                "scored": len(scores),
                "best_fraction": best[0],
                "shared": best[1],
                "url": best[2],
                "caption_opening": text[:180],
            }
        )
    write_csv("report_captions.csv", rows, SCAN)


if __name__ == "__main__":
    {"collect": collect, "compare": compare}[sys.argv[1]]()
