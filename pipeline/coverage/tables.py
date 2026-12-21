"""Roll pages up to dates while preserving empty opportunities."""

from collections import defaultdict


def build_calendar(records, pages, caption_dates):
    """Separate expected dates, recording evidence and optional Vanderbilt checks."""
    grouped = defaultdict(list)
    for p in pages:
        grouped[p["show"], p["air_date"]].append(p)
    dates = {(r["show"], r["air_date"]): r for r in caption_dates}
    calendar = []
    coverage = []
    validation = []
    exceptions = []
    for r in records:
        k = r["show"], r["date"]
        if r["status"] != "regular":
            exceptions.append(
                {name: r[name] for name in ("show", "date", "status", "identifiers")}
            )
            continue
        row = {
            name: r[name]
            for name in (
                "show",
                "date",
                "period_start",
                "evidence",
                "expected_hours_et",
                "recorded_in_slot",
                "slot_evidence",
            )
        }
        row["recorded_any_hour"] = int(bool(r["identifiers"]))
        calendar.append(row)
        docs = grouped[k]
        match = dates.get(k, {})
        coverage.append(
            {
                **row,
                "n_transcripts": len(docs),
                "words": sum(int(p["words"]) for p in docs),
                "explicit_excerpts": sum(int(p["explicit_excerpt"]) for p in docs),
                "caption_coverage": match.get("caption_coverage", ""),
            }
        )
        if r["show"] == "fox-report":
            validation.append(
                {
                    "date": r["date"],
                    "vanderbilt_segments": r["vanderbilt_segments"],
                    "recorded_any_hour": row["recorded_any_hour"],
                    "recorded_in_slot": row["recorded_in_slot"],
                    "slot_evidence": row["slot_evidence"],
                }
            )
    return {
        "calendar": calendar,
        "coverage": coverage,
        "fox_report_check": validation,
        "exceptions": exceptions,
    }
