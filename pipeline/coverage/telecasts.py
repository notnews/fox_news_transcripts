"""Compare regular calendar opportunities with catalog dates and pages."""

from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from pipeline.baseline.pile import ROOT
from pipeline.coverage import schedule
from pipeline.coverage.extended_days import LABELS
from pipeline.coverage.report_days import joined, website
from pipeline.recovery.recovery_results import read_csv, write_csv
from pipeline.recovery.sitemap_scan import SCAN

PERIODS = read_csv(Path(__file__).with_name("program_periods.csv"))
ALIASES = {
    **LABELS,
    "The First 100 Days": "the-first-100-days",
    "Fox News Night": "fox-news-night",
    "Fox News at Night": "fox-news-night",
    "Fox News at Night With Shannon Bream": "fox-news-night",
    "Geraldo at Large": "at-large",
}


INDEX = schedule.period_index(PERIODS)


def regular(show, day):
    """Look up a date in the historical inventory."""
    return schedule.regular(show, day, INDEX)


def recordings():
    """Union IDs before dates and preserve labels without a program mapping."""
    records = {}
    for r in pq.read_table(ROOT / "recordings.parquet").to_pylist():
        key = r["identifier"]
        if key in records:
            raise ValueError(key)
        records[key] = {
            "identifier": key,
            "label": r["show"],
            "show": r["show_tag"] or ALIASES.get(r["show"], ""),
            "date": str(r["date_eastern"]),
            "time_et": r["time_eastern"],
            "stanford": 1,
            "cc_export": 0,
            "cc_words": "",
        }
    for r in read_csv(SCAN / "cc_index.csv"):
        key = r["identifier"]
        show = r["show"] if r["show"] != "unmapped" else ""
        row = records.setdefault(
            key,
            {
                "identifier": key,
                "label": " ".join(key.split("_")[3:]),
                "show": show,
                "date": r["date"],
                "time_et": r["time_et"],
                "stanford": 0,
            },
        )
        if (row["date"], row["time_et"], row["show"]) != (
            r["date"],
            r["time_et"],
            show,
        ):
            raise ValueError((key, row, r))
        row.update(cc_export=1, cc_words=int(r["words"]))
    return list(records.values())


def main():
    """Separate calendar, catalog and dated website evidence."""
    records = recordings()
    write_csv("recording_links.csv", records, SCAN)
    unknown = defaultdict(list)
    for r in records:
        if not r["show"]:
            unknown[r["label"] or "", r["date"]].append(r["identifier"])
    write_csv(
        "other_dates.csv",
        [
            {
                "label": label,
                "date": d,
                "recordings": len(ids),
                "identifiers": "|".join(sorted(ids)),
            }
            for (label, d), ids in sorted(unknown.items())
        ],
        SCAN,
    )
    segments = {
        (r["show"], r["date"]): int(r["vanderbilt_segments"])
        for r in read_csv(SCAN / "left.csv")
        if int(r["vanderbilt_segments"])
    }
    rows = list(schedule.calendar(records, segments, INDEX))
    write_csv("calendar.csv", rows, SCAN)
    matches = joined(rows)
    write_csv("calendar_join.csv", matches, SCAN)
    lookup = {(r["show"], r["date"]): r for r in rows}
    pages = list(website())
    for page in pages:
        row = lookup.get((page["show"], page["date"]), {})
        page.update(
            status=row.get("status", "no_key"),
            schedule_status=(
                regular(page["show"], page["date"])[0]
                if page["show"] and page["date"]
                else ""
            ),
            slot_evidence=row.get("slot_evidence", ""),
            catalog=row.get("catalog", ""),
            recorded_in_slot=row.get("recorded_in_slot", ""),
        )
    write_csv("page_links.csv", pages, SCAN)
    if sum(r["web_pages"] for r in matches) != sum(
        p["eligibility"] == "eligible" and p["status"] != "no_key" for p in pages
    ):
        raise ValueError("Unreconciled website counts")
    groups = defaultdict(Counter)
    for r in matches:
        for year in ("all", r["date"][:4], r["date"][:7]):
            g = groups[r["show"], year, r["status"]]
            g["dates"] += 1
            g["catalog"] += r["catalog"]
            g["slot_defined"] += int(bool(r["expected_hours_et"]))
            g["recorded_in_slot"] += int(bool(r["recorded_in_slot"]))
            for reason in ("other_label", "no_start", "no_stanford_day"):
                g[reason] += int(r["slot_evidence"] == reason)
            g["web_dates"] += int(r["web_pages"] > 0)
            g["web_and_slot"] += int(r["web_pages"] > 0 and bool(r["recorded_in_slot"]))
            g["web_without_catalog"] += int(r["web_pages"] > 0 and not r["catalog"])
            g["n_transcripts"] += r["web_pages"]
            g["words"] += r["web_words"]
    for g in groups.values():
        if (
            g["slot_defined"]
            != g["recorded_in_slot"]
            + g["other_label"]
            + g["no_start"]
            + g["no_stanford_day"]
        ):
            raise ValueError(g)
        g["mean_words"] = (
            round(g["words"] / g["n_transcripts"], 1) if g["n_transcripts"] else ""
        )
    for unit in ["year", "month"]:
        write_csv(
            f"calendar_{unit}.csv",
            [
                {
                    "show": s,
                    unit: y,
                    "status": k,
                    **v,
                }
                for (s, y, k), v in sorted(groups.items())
                if (len(y) == 7) == (unit == "month")
            ],
            SCAN,
        )


if __name__ == "__main__":
    main()
