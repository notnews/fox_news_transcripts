"""Rebuild the four show and network summaries with the Python standard library."""

import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(days, pages):
    """Measure publication extent on pages and availability on regular dates."""
    slots = [r for r in days if r["recorded_in_slot"] == "1"]
    lengths = [int(p["words"]) for p in pages]
    represented = sum(int(r["n_transcripts"]) > 0 for r in days)
    return {
        "regular_dates": len(days),
        "represented_dates": represented,
        "zero_page_dates": len(days) - represented,
        "recorded_in_slot": len(slots),
        "represented_in_slot": sum(int(r["n_transcripts"]) > 0 for r in slots),
        "n_transcripts": len(pages),
        "outside_regular": sum(r["schedule_status"] != "regular" for r in pages),
        "explicit_excerpts": sum(int(p["explicit_excerpt"]) for p in pages),
        "delayed_caption": sum(p["date_basis"] == "delayed_caption" for p in pages),
        "words": sum(lengths),
        "mean_words": round(sum(lengths) / len(lengths), 1) if lengths else None,
        "median_words": median(lengths) if lengths else None,
        "measured_pages": sum(bool(p["caption_coverage"]) for p in pages),
        **{
            label: sum(p["extent"] == label for p in pages)
            for label in (
                "interview",
                "segment",
                "multiple_segments",
                "substantially_complete",
                "unknown",
            )
        },
    }


def groups(rows, field, size, by_show):
    """Include page-only periods and regular periods with zero pages."""
    result = defaultdict(list)
    for row in rows:
        key = row["show"] if by_show else "all", row[field][:size]
        result[key].append(row)
    return result


def main(folder):
    """Recompute from two delivered CSVs, without requiring the original archive."""
    with (folder / "coverage.csv").open(newline="") as f:
        calendar = list(csv.DictReader(f))
    with (folder / "pages.csv").open(newline="") as f:
        pages = list(csv.DictReader(f))
    for unit, size in [("year", 4), ("month", 7)]:
        for prefix in ["show_", ""]:
            dates = groups(calendar, "date", size, bool(prefix))
            docs = groups(pages, "air_date", size, bool(prefix))
            rows = [
                {"show": k[0], unit: k[1], **summarize(dates[k], docs[k])}
                for k in sorted(dates.keys() | docs.keys())
            ]
            with (folder / f"{prefix}{unit}.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
