"""Compare competing program attributions against public recording snippets."""

import gzip
import json
import sys
import time
from collections import Counter, defaultdict

import pyarrow as pa
import pyarrow.parquet as pq
from archive_news_cc.fetch import fetch_details_html, make_session, write_atomic
from archive_news_cc.parse import parse_captions

from pipeline.baseline.caption_matches import grams
from pipeline.baseline.captions import path_for
from pipeline.baseline.pile import ROOT
from pipeline.coverage.selection import file_hash
from pipeline.history.show_diagnosis import KELLY, coverage, passes
from pipeline.recovery.recovery_results import read_csv, write_csv
from pipeline.recovery.show_search import DIR, OUT, available
from pipeline.recovery.story_frame import STORIES

COMPETING = {
    "2014-08-13": "your-world",
    "2015-01-19": "your-world",
    "2016-01-13": "hannity",
    "2014-05-21": "hannity",
    "2014-06-24": "hannity",
    "2014-08-06": "hannity",
}
SLOTS = {
    "The Kelly File": "21:00:00",
    "Hannity": "22:00:00",
    "Your World With Neil Cavuto": "16:00:00",
    "Glenn Beck": "17:00:00",
    "FOX News Watch": "14:30:00",
    "FOX Report": "19:00:00",
}


def targets():
    """Use the historical Eastern slots before comparing any words."""
    wanted = {
        day: {
            "The Kelly File",
            "Hannity" if show == "hannity" else "Your World With Neil Cavuto",
        }
        for day, show in COMPETING.items()
    }
    wanted.update(
        {
            "2010-01-02": {"FOX News Watch", "FOX Report"},
            "2010-06-29": {"Glenn Beck", "FOX Report"},
            "2010-01-15": {"Glenn Beck", "FOX Report"},
            "2015-06-02": {"The Kelly File"},
            "2015-06-03": {"The Kelly File"},
            "2015-07-29": {"The Kelly File"},
            "2016-01-21": {"The Kelly File"},
        }
    )
    for page in read_csv(DIR / "decisions.csv"):
        if page["decision"] == "program_review":
            wanted.setdefault(page["air_date"], set()).add("The Kelly File")
    ids = {}
    for r in pq.read_table(ROOT / "recordings.parquet").to_pylist():
        day, show = str(r["date_eastern"]), r["show"]
        if show in wanted.get(day, ()) and r["time_eastern"] == SLOTS[show]:
            if (day, show) in ids:
                raise ValueError(day)
            ids[day, show] = r["identifier"]
    missing = {(day, show) for day in wanted for show in wanted[day]} - ids.keys()
    if missing:
        raise ValueError(missing)
    return ids


def collect():
    """Use one serial session, no automatic retries on failure."""
    with make_session(timeout=45, retries=0) as session:
        for name in targets().values():
            path = path_for(name)
            if not path.exists():
                time.sleep(35)
                for _ in range(20):
                    try:
                        available()
                        break
                    except RuntimeError:
                        time.sleep(60)
                else:
                    available()
                write_atomic(path, fetch_details_html(session, name), compress=True)


def compare():
    """Measure page phrase containment in the competing same-day broadcasts."""
    ids = targets()
    days = {day for day, _ in ids}
    texts = defaultdict(dict)
    for src in (
        OUT / "analysis.parquet",
        DIR / "classified.parquet",
        STORIES / "classified.parquet",
    ):
        for batch in pq.ParquetFile(src).iter_batches(128):
            for r in batch.to_pylist():
                day = str(r["air_date"])
                if day in days and (
                    r["notice_show"]
                    in {"the-kelly-file", "glenn-beck", "fox-news-watch"}
                    or src.parent == DIR
                ):
                    texts[day][r["url"]] = r["text"]
    rows = []
    captions = {}
    sources = []
    for name in ids.values():
        path = path_for(name)
        cap = parse_captions(gzip.decompress(path.read_bytes()))
        captions[name] = (len(cap.split()), grams(cap))
        sources.append(
            {"identifier": name, "sha256": file_hash(path), "words": len(cap.split())}
        )
    write_csv("caption_sources.csv", sources, DIR)
    for (day, show), name in sorted(ids.items()):
        count, phrases = captions[name]
        for url, text in texts[day].items():
            q = grams(text)
            second, alternative = max(
                (len(q & other), key)
                for key, (_, other) in captions.items()
                if key != name and other
            )
            shared = len(q & phrases)

            rows.append(
                {
                    "date": day,
                    "show": show,
                    "identifier": name,
                    "url": url,
                    "caption_words": count,
                    "alternative": alternative,
                    "alternative_fraction": second / len(q) if q else None,
                    "supported": (
                        int(passes(shared, len(q), second)) if phrases else None
                    ),
                    "page_phrases": len(q),
                    "shared": len(q & phrases) if phrases else None,
                    "caption_fraction": (
                        len(q & phrases) / len(phrases) if phrases and q else None
                    ),
                    "fraction": len(q & phrases) / len(q) if phrases and q else None,
                }
            )
    write_csv("slot_checks.csv", rows, DIR)
    apply_checks(rows)


def apply_checks(rows):
    """Use captions to adjudicate only the eligible program-review queue."""
    evidence = {r["url"]: r for r in rows if r["show"] == "The Kelly File"}
    decisions = read_csv(DIR / "decisions.csv")
    selected = {}
    for r in decisions:
        choice = r["decision"]
        if choice == "program_review":
            match = evidence[r["url"]]
            if match["date"] != r["air_date"]:
                raise ValueError(r["url"])
            if match["supported"]:
                choice = "caption_supported"
        r["reviewed_decision"] = choice
        if choice in {"retain", "caption_supported"}:
            selected[r["url"]] = choice
    write_csv("reviewed_decisions.csv", decisions, DIR)
    inputs = pq.read_table(DIR / "classified.parquet")
    new = []
    for r in inputs.to_pylist():
        if r["url"] in selected:
            r["reviewed_show"] = KELLY
            r["evidence"] = selected[r["url"]]
            new.append(r)
    if len(new) != len(selected) or len({r["text_id"] for r in new}) != len(new):
        raise ValueError("Supplement keys disagree")
    pq.write_table(
        pa.Table.from_pylist(
            new,
            schema=inputs.schema.append(pa.field("reviewed_show", pa.string())).append(
                pa.field("evidence", pa.string())
            ),
        ),
        DIR / "reviewed_supplement.parquet",
    )
    disputed = {
        r["air_date"]
        for r in read_csv(DIR / "old_kelly.csv")
        if r["status"] != "supported"
    }
    coverage(Counter(str(r["air_date"]) for r in new), disputed, "reviewed_")
    products = [
        "slot_checks.csv",
        "caption_sources.csv",
        "reviewed_supplement.parquet",
        "reviewed_decisions.csv",
        "reviewed_dates.csv",
        "reviewed_summary.csv",
        "hashes.json",
    ]
    (DIR / "reviewed_hashes.json").write_text(
        json.dumps({name: file_hash(DIR / name) for name in products}, indent=2) + "\n"
    )


if __name__ == "__main__":
    {"collect": collect, "compare": compare, "targets": targets}[sys.argv[1]]()
