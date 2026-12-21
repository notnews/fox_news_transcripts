"""Reconcile ordinary-title yields and update coverage on the original keys."""

from collections import Counter, defaultdict
from zipfile import ZIP_DEFLATED, ZipFile

import pyarrow.parquet as pq

from pipeline.recovery.recovery_results import SELECTION, read_csv, write_csv
from pipeline.recovery.story_frame import STORIES


def stages(before, restored, sitemap, ordinary, wayback=0):
    """Credit a newly represented day to its first qualifying source only."""
    for source, count in [
        ("v3.1", before),
        ("caption_restored", restored),
        ("sitemap", sitemap),
        ("ordinary_story", ordinary),
        ("wayback", wayback),
    ]:
        if count:
            return source
    return "unrepresented"


def main():
    """Include empty days and cross-check historical coverage independently."""
    by_date = defaultdict(Counter)
    cols = ["air_date", "notice_show", "published_date", "source"]
    for r in pq.read_table(STORIES / "analysis.parquet", columns=cols).to_pylist():
        day = r["air_date"]
        if day and 0 <= (r["published_date"] - day).days <= 30:
            by_date[str(day), r["notice_show"]][r["source"]] += 1
    updated = []
    for r in read_csv(SELECTION / "coverage.csv"):
        counts = by_date[r["date"], r["show"]]
        if counts["v3.1"] != int(r["screened_lag_0_30"]):
            raise ValueError(f"Baseline differs at {r['date']} {r['show']}")
        first = stages(
            counts["v3.1"],
            counts["caption_restored"],
            counts["sitemap"],
            counts["ordinary_story"],
            counts["wayback"],
        )
        updated.append(
            {
                "basis": r["basis"],
                "date": r["date"],
                "show": r["show"],
                "baseline": r["status"],
                "original": counts["v3.1"],
                "caption_restored": counts["caption_restored"],
                "sitemap": counts["sitemap"],
                "ordinary_story": counts["ordinary_story"],
                "wayback": counts["wayback"],
                "total": sum(counts.values()),
                "first_source": first,
            }
        )
    write_csv("coverage.csv", updated, STORIES)
    months = defaultdict(Counter)
    for row in updated:
        key = row["basis"], row["date"][:7], row["show"]
        months[key]["dates"] += 1
        months[key]["baseline_dates"] += int(row["original"] > 0)
        months[key]["updated_dates"] += int(row["total"] > 0)
        months[key]["ordinary_gains"] += int(row["first_source"] == "ordinary_story")
        months[key]["wayback_gains"] += int(row["first_source"] == "wayback")
        months[key]["transcripts"] += row["total"]
    monthly = [
        {"basis": basis, "month": month, "show": show, **counts}
        for (basis, month, show), counts in sorted(months.items())
    ]
    write_csv("coverage_month.csv", monthly, STORIES)
    sources = {
        r["url"]: r
        for r in pq.read_table(
            STORIES / "sources.parquet", columns=["url", "status", "raw"]
        ).to_pylist()
    }
    ledger = {r["url"]: r for r in read_csv(STORIES / "decisions.csv")}
    frame = read_csv(STORIES / "frame.csv")
    result = []
    for label in ("random", "named", "follow_up", "all"):
        selected = [r["path"] for r in frame if label == "all" or r[label] == "True"]
        result.append(
            {
                "group": label,
                "selected": len(selected),
                "with_body": sum(bool(sources[p]["raw"]) for p in selected),
                "not_found": sum(sources[p]["status"] == 404 for p in selected),
                "unresolved_http": sum(
                    sources[p]["status"] not in {200, 404} for p in selected
                ),
                "candidates": sum(ledger[p]["state"] == "candidate" for p in selected),
                "added": sum(ledger[p]["decision"] == "retain" for p in selected),
                "via_wayback": sum(
                    ledger[p]["decision"] == "retain"
                    and ledger[p]["retrieval"] == "wayback"
                    for p in selected
                ),
            }
        )
    write_csv("yield.csv", result, STORIES)
    with ZipFile(STORIES / "coverage.zip", "w", compression=ZIP_DEFLATED) as archive:
        for name in [
            "coverage.csv",
            "coverage_month.csv",
            "yield.csv",
            "publication_month.csv",
        ]:
            archive.write(STORIES / name, name)
        for name in ["schedule_days.csv", "recorded_days.csv", "unmapped.csv"]:
            archive.write(SELECTION / name, name)
        for name in ["ordinary", "selection", "recovery"]:
            archive.write(f"audit/{name}.md", f"{name}.md")


if __name__ == "__main__":
    main()
