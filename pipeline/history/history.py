"""Compare the historical scrape with program coverage across the full window."""

from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from statistics import median

from pipeline.baseline.pile import ROOT
from pipeline.recovery.recovery_results import read_csv, write_csv
from pipeline.recovery.sitemap_scan import SCAN

YEARS = range(2003, 2025)


def aggregate(rows):
    """Keep same-slot dates separate from calendar dates with any web text."""
    c = Counter()
    for r in rows:
        pages = int(r["web_pages"])
        c["dates"] += 1
        c["catalog"] += int(r["catalog"])
        c["recorded_in_slot"] += int(r["recorded_in_slot"] or 0)
        c["web_and_slot"] += int(r["recorded_in_slot"] == "1" and pages > 0)
        c["represented"] += int(pages > 0)
        c["pages"] += pages
        c["words"] += int(r["web_words"])
    return {
        **c,
        "mean_words": round(c["words"] / c["pages"], 1) if c["pages"] else None,
        "slot_pct": (
            round(100 * c["web_and_slot"] / c["recorded_in_slot"], 1)
            if c["recorded_in_slot"]
            else None
        ),
    }


def changes(panel):
    """Compare adjacent years on common months, with the same scheduled hour."""
    for (show, year), current in sorted(panel.items()):
        prior = panel.get((show, year - 1), [])

        def key(r):
            return r["date"][5:7], r["expected_hours_et"]

        common = {key(r) for r in current if r["recorded_in_slot"] == "1"} & {
            key(r) for r in prior if r["recorded_in_slot"] == "1"
        }
        common = {
            k
            for k in common
            if k[1] and "|" not in k[1] and (year != 2024 or k[0] < "08")
        }
        if not common:
            continue
        a, b = [
            aggregate(
                [r for r in group if key(r) in common and r["recorded_in_slot"] == "1"]
            )
            for group in [prior, current]
        ]
        if min(a.get("dates", 0), b.get("dates", 0)) < 10:
            continue
        delta = round(b["slot_pct"] - a["slot_pct"], 1)
        ratio = None
        if min(a["pages"], b["pages"]) >= 10:
            ratio = round(b["mean_words"] / a["mean_words"], 3)
        yield {
            "show": show,
            "year": year,
            "common_month_hours": "|".join("-".join(k) for k in sorted(common)),
            "prior_recorded": a["dates"],
            "recorded": b["dates"],
            "prior_pct": a["slot_pct"],
            "pct": b["slot_pct"],
            "change_pp": delta,
            "prior_pages": a["pages"],
            "pages": b["pages"],
            "prior_mean": a["mean_words"],
            "mean": b["mean_words"],
            "length_ratio": ratio,
        }


def windows(pages, calendar):
    """Compare 20 consecutive pages on each side of every eligible date."""
    slots = {
        (r["show"], r["date"]): r["expected_hours_et"]
        for r in calendar
        if r["recorded_in_slot"] == "1" and "|" not in r["expected_hours_et"]
    }
    groups = defaultdict(list)
    for r in pages:
        key = r["show"], r["date"]
        if key in slots and r["eligibility"] == "eligible":
            groups[r["show"], slots[key]].append((r["date"], r["url"], int(r["words"])))
    for (show, hour), group in sorted(groups.items()):
        group.sort()
        for i in range(20, len(group) - 19):
            if group[i][0] == group[i - 1][0]:
                continue
            before, after = group[i - 20 : i], group[i : i + 20]
            start, end = before[0][0], after[-1][0]
            if (date.fromisoformat(end) - date.fromisoformat(start)).days > 120:
                continue
            a, b = [[n for _, _, n in g] for g in (before, after)]
            yield {
                "show": show,
                "hour_et": hour,
                "start": start,
                "split": after[0][0],
                "end": end,
                "prior_median": median(a),
                "median": median(b),
                "prior_long": sum(n >= 6000 for n in a),
                "long": sum(n >= 6000 for n in b),
                "prior_url": before[-1][1],
                "url": after[0][1],
            }


def caption_test(switches, pages):
    """Check for simultaneous changes in the lengths of the broadcasts."""
    counts = {
        r["identifier"]: int(r["words"]) for r in read_csv(ROOT / "caption_dates.csv")
    }
    pairs = {
        r["url"]: r
        for r in read_csv(ROOT / "caption_pairs.csv")
        if r["notice_show"] == "the-five" and r["control"]
    }
    for switch in switches:
        if switch["show"] != "the-five":
            continue
        for p in pages:
            if (
                p["show"] != switch["show"]
                or not switch["start"] <= p["date"] <= switch["end"]
                or p["recorded_in_slot"] != "1"
                or p["eligibility"] != "eligible"
            ):
                continue
            pair = pairs.get(p["url"], {})
            yield {
                "date": p["date"],
                "url": p["url"],
                "split": switch["split"],
                "period": "before" if p["date"] < switch["split"] else "after",
                "web_words": p["words"],
                "identifier": pair.get("identifier", ""),
                "caption_words": counts.get(pair.get("identifier")),
                "shared": pair.get("same_day"),
                "control_id": pair.get("control_id"),
                "control_shared": pair.get("control"),
            }


def main():
    """Expose variation in raw page mix independently of the broadcast calendar."""
    legacy = {
        int(r["year"]): r
        for r in read_csv(Path("data/audit/annual.csv"))
        if r["release"] == "refresh"
    }
    annual = defaultdict(list)
    panel = defaultdict(list)
    calendar = read_csv(SCAN / "calendar_join.csv")
    splits = list(windows(read_csv(SCAN / "page_links.csv"), calendar))
    write_csv("length_windows.csv", splits, SCAN)
    write_csv(
        "length_switches.csv",
        [r for r in splits if abs(r["long"] - r["prior_long"]) == 20],
        SCAN,
    )
    checks = list(
        caption_test(
            read_csv(SCAN / "length_switches.csv"), read_csv(SCAN / "page_links.csv")
        )
    )
    if checks:
        write_csv("switch_captions.csv", checks, SCAN)
    for r in calendar:
        if r["status"] == "regular":
            y = int(r["date"][:4])
            annual[y].append(r)
            panel[r["show"], y].append(r)
    result = []
    for year in YEARS:
        r = legacy[year]
        result.append(
            {
                "year": year,
                **{
                    "refresh_" + k: r[k]
                    for k in (
                        "positive",
                        "transcript_positive",
                        "mean_positive",
                        "mean_transcript",
                    )
                },
                **aggregate(annual[year]),
            }
        )
    write_csv("history.csv", result, SCAN)
    write_csv(
        "changes.csv", sorted(changes(panel), key=lambda r: -abs(r["change_pp"])), SCAN
    )
    monthly = defaultdict(list)
    for group in annual.values():
        for r in group:
            monthly[r["date"][:7]].append(r)
    write_csv(
        "history_month.csv",
        [{"month": m, **aggregate(rows)} for m, rows in sorted(monthly.items())],
        SCAN,
    )


if __name__ == "__main__":
    main()
