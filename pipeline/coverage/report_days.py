"""Build a show-date left table before joining any web-page counts."""

import csv
import gzip
import re
from collections import Counter, defaultdict
from datetime import date

import pyarrow.parquet as pq

from pipeline.coverage.report_matches import crosswalk
from pipeline.coverage.selection import OUT as SELECTION
from pipeline.history.show_diagnosis import core
from pipeline.recovery.recovery_results import read_csv, write_csv
from pipeline.recovery.show_search import DIR, OUT
from pipeline.recovery.sitemap_scan import SCAN


def cues(index):
    """Screen for program names away from the edges of recording captions."""
    evidence = {}
    for file in sorted(SCAN.glob("captions_*.csv.gz")):
        with gzip.open(file, "rt") as f:
            for r in csv.DictReader(f):
                key = r["identifier"]
                item = index[key]
                if (
                    item["file"] != file.name
                    or item["words"] != int(r["words"])
                    or key in evidence
                ):
                    continue
                tokens = r["text"].lower().split()
                middle = " ".join(tokens[len(tokens) // 10 : 9 * len(tokens) // 10])
                pattern = {
                    "fox-report": r"\bfox report\b",
                    "glenn-beck": r"\bglenn beck\b",
                    "fox-news-watch": r"\b(?:fox )?news watch\b",
                    "the-kelly-file": r"\bkelly file\b",
                }.get(item["show"])
                evidence[key] = len(re.findall(pattern, middle)) if pattern else 0
    return evidence


def frame(index):
    """Union the three inventories, pooling simultaneous east and west feeds."""
    times = defaultdict(set)
    ids = defaultdict(set)
    cc = defaultdict(set)
    vandy = Counter()
    for r in read_csv(OUT / "additional_days.csv"):
        key = r["date"], r["show"]
        if key in vandy:
            raise ValueError(key)
        vandy[key] = int(r["vanderbilt_segments"])
        times[key].update(filter(None, r["times_et"].split("|")))
        ids[key].update(filter(None, r["identifiers"].split("|")))
    for name, r in index.items():
        if r["show"] == "unmapped":
            continue
        key = str(r["date"]), r["show"]
        cc[key].add(name)
        times[key].add(str(r["time_et"]))
    signs = cues(index)
    for key in sorted(set(vandy) | set(cc)):
        day, show = key
        found = {i for i in cc[key] if index[i]["words"]}
        row = {
            "date": day,
            "show": show,
            "vanderbilt_segments": vandy[key],
            "stanford_recordings": len(ids[key]),
            "cc_recordings": len(cc[key]),
            "with_text": len(found),
            "middle_title": int(any(signs[i] for i in found)),
            "times_et": "|".join(sorted(times[key])),
            "identifiers": "|".join(sorted(cc[key] | ids[key])),
        }
        row["common_slot"] = int(core(row))
        row["overnight_only"] = int(
            not vandy[key] and all(t < "06" for t in times[key])
        )
        row["new_date"] = int(key not in vandy)
        yield row


def website():
    """Keep missing show dates and distinguish checked versus tentative credits."""
    seen = set()
    conflicts = {
        r["url"] for r in read_csv(DIR / "old_kelly.csv") if r["status"] != "supported"
    }
    for file in (
        OUT / "analysis.parquet",
        DIR / "reviewed_supplement.parquet",
        SCAN / "supplement.parquet",
    ):
        if not file.exists() and file.parent == SCAN:
            continue
        cols = [
            "url",
            "text_id",
            "words",
            "air_date",
            "published_date" if file.parent == OUT else "publication_lag_days",
            "reviewed_show" if file.parent == DIR else "notice_show",
        ]
        for r in pq.read_table(file, columns=cols).to_pylist():
            day = r["air_date"]
            if r["url"] in seen:
                raise ValueError(r["url"])
            seen.add(r["url"])
            lag = (
                (r["published_date"] - day).days
                if day and file.parent == OUT
                else r.get("publication_lag_days")
            )
            reason = "eligible"
            if r["url"] in conflicts:
                reason = "disputed"
            elif not r[cols[-1]]:
                reason = "no_show"
            elif not day:
                reason = "no_date"
            elif lag is None or not 0 <= lag <= 30:
                reason = "lag_review"
            yield {
                "url": r["url"],
                "text_id": r["text_id"],
                "show": r[cols[-1]],
                "date": str(day or ""),
                "lag": lag,
                "words": r["words"],
                "eligibility": reason,
                "input": file.name,
            }


def joined(rows):
    """Count eligible pages while retaining every opportunity."""
    pages = Counter()
    words = Counter()
    for r in website():
        if r["eligibility"] == "eligible":
            pages[r["date"], r["show"]] += 1
            words[r["date"], r["show"]] += r["words"]
    return [
        {
            **r,
            "web_pages": pages[r["date"], r["show"]],
            "web_words": words[r["date"], r["show"]],
        }
        for r in rows
    ]


def inventory(extra):
    """Keep source distinctions and reject duplicate show dates across frames."""
    keys = set()
    for basis, source in [
        ("schedule", read_csv(SELECTION / "schedule_days.csv")),
        ("recorded", read_csv(SELECTION / "recorded_days.csv")),
        ("extension", extra),
    ]:
        for r in source:
            key = r["date"], r["show"]
            if key in keys:
                raise ValueError(key)
            keys.add(key)
            overnight = (
                ""
                if basis == "schedule"
                else int(str(r["overnight_only"]) in {"True", "1"})
            )
            yield {
                "basis": basis,
                "date": key[0],
                "show": key[1],
                "times_et": r.get("time_et", r.get("times_et", "")),
                "overnight_only": overnight,
                "stanford_recordings": r.get(
                    "recordings", r.get("stanford_recordings", "")
                ),
                "vanderbilt_segments": r.get("vanderbilt_segments", ""),
                "cc_recordings": r.get("cc_recordings", ""),
                "with_text": r.get("with_text", ""),
                "middle_title": r.get("middle_title", ""),
                "common_slot": r.get("common_slot", ""),
                "identifiers": r.get("identifiers", ""),
                "source": r.get("source", ""),
                "support": r.get("support", ""),
            }


def summarize(records):
    """Count dates with a page separately from the number of pages."""
    groups = defaultdict(Counter)
    for r in records:
        key = r["basis"], r["date"][:4], r["show"]
        group = groups[key]
        group["dates"] += 1
        group["represented"] += int(r["web_pages"] > 0)
        group["pages"] += r["web_pages"]
    return [
        {"basis": b, "year": y, "show": s, **v}
        for (b, y, s), v in sorted(groups.items())
    ]


def weekday_slots(records):
    """Count each recorded weekday once per observed start hour."""
    groups = defaultdict(Counter)
    for r in records:
        if r["basis"] != "recorded" or date.fromisoformat(r["date"]).weekday() >= 5:
            continue
        for hour in {t[:2] for t in r["times_et"].split("|") if t}:
            group = groups[r["show"], hour, r["date"][:4]]
            group["dates"] += 1
            group["represented"] += int(r["web_pages"] > 0)
            group["pages"] += r["web_pages"]
            group["words"] += r["web_words"]
    return [
        {
            "show": s,
            "hour_et": h,
            "year": y,
            **v,
            "mean_words": round(v["words"] / v["pages"], 1) if v["pages"] else "",
        }
        for (s, h, y), v in sorted(groups.items())
    ]


def main():
    """Freeze the opportunity table independently of the outcome."""
    rows = list(frame(crosswalk()))
    write_csv("left.csv", rows, SCAN)
    complete = list(inventory(rows))
    write_csv("all_dates.csv", complete, SCAN)
    matches = joined(complete)
    write_csv("all_join.csv", matches, SCAN)
    write_csv("all_year.csv", summarize(matches), SCAN)
    write_csv("weekday_slots.csv", weekday_slots(matches), SCAN)
    linked = [
        {**r, "web_pages": m["web_pages"]}
        for r, m in zip(
            rows, [r for r in matches if r["basis"] == "extension"], strict=True
        )
    ]
    write_csv("left_join.csv", linked, SCAN)
    aggregate = defaultdict(Counter)
    for r in linked:
        for year in ("all", r["date"][:4]):
            for scope in ["all", "common"] if r["common_slot"] else ["all"]:
                group = aggregate[r["show"], year, scope]
                group["dates"] += 1
                for col in [
                    "vanderbilt_segments",
                    "stanford_recordings",
                    "cc_recordings",
                    "with_text",
                    "middle_title",
                    "overnight_only",
                    "new_date",
                    "web_pages",
                ]:
                    group[col] += int(r[col] > 0)
    write_csv(
        "left_year.csv",
        [
            {"show": s, "year": y, "scope": t, **v}
            for (s, y, t), v in sorted(aggregate.items())
        ],
        SCAN,
    )


if __name__ == "__main__":
    main()
