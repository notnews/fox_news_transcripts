"""Build scheduled show-dates independently of observed web pages."""

from collections import defaultdict
from datetime import date, timedelta

DAYS = {
    "daily": range(7),
    "wd": range(5),
    "sat": [5],
    "sun": [6],
    "weekend": [5, 6],
    "tue_sat": range(1, 6),
}


def period_index(periods):
    """Reject overlapping rules, even if the first rule has no recording."""
    index = {}
    for p in periods:
        day = date.fromisoformat(p["start"])
        end = date.fromisoformat(p["end"])
        if day > end or not p["source"].startswith("https://") or p["days"] not in DAYS:
            raise ValueError(p)
        while day <= end:
            key = p["show"], day.isoformat()
            if key in index:
                raise ValueError(key)
            index[key] = p
            day += timedelta(days=1)
    return index


def regular(show, day, index):
    """Return the expected start hour or a reason to omit the date."""
    rule = index.get((show, day))
    if not rule:
        return "outside_window", ""
    if date.fromisoformat(day).weekday() not in DAYS[rule["days"]]:
        return "off_day", ""
    return "regular", rule["hours_et"]


def calendar(records, segments, index):
    """Retain both unmatched catalog entries and dates absent from the catalog."""
    observed = defaultdict(list)
    slots = defaultdict(list)
    stanford_dates = set()
    for r in records:
        slots[r["date"], r["time_et"][:2]].append(r)
        if r["stanford"]:
            stanford_dates.add(r["date"])
        if r["show"]:
            observed[r["show"], r["date"]].append(r)
    keys = (
        set(observed)
        | set(segments)
        | {k for k in index if regular(*k, index)[0] == "regular"}
    )
    for show, day in sorted(keys):
        status, hours = regular(show, day, index)
        rule = index.get((show, day), {})
        group = sorted(
            observed[show, day], key=lambda x: (x["time_et"], x["identifier"])
        )
        starts = [r["time_et"] for r in group]
        match = any(t[:2] in hours.split("|") for t in starts)
        other = [
            r for h in hours.split("|") for r in slots[day, h] if r["show"] != show
        ]
        if not hours:
            evidence = "no_hour"
        elif match:
            evidence = "same_show"
        elif other:
            evidence = "other_label"
        elif day not in stanford_dates:
            evidence = "no_stanford_day"
        else:
            evidence = "no_start"
        vandy = segments.get((show, day), 0)
        yield {
            "show": show,
            "date": day,
            "status": status,
            "period_start": rule.get("start", ""),
            "evidence": rule.get("evidence", ""),
            "expected_hours_et": hours,
            "catalog": int(bool(group or vandy)),
            "recorded_in_slot": int(match) if hours else "",
            "slot_evidence": evidence,
            "other_ids": (
                "|".join(sorted(r["identifier"] for r in other)) if not match else ""
            ),
            "vanderbilt_segments": vandy,
            "stanford": sum(r["stanford"] for r in group),
            "cc_export": sum(r["cc_export"] for r in group),
            "with_cc_text": sum(bool(r["cc_words"]) for r in group),
            "times_et": "|".join(starts),
            "identifiers": "|".join(r["identifier"] for r in group),
        }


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
