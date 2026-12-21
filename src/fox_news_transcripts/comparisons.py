"""Check historical schedule assumptions and compare common time slots."""

from collections import Counter, defaultdict
from datetime import date, timedelta

from fox_news_transcripts.sources import WORK, read_csv

SELECTION = WORK / "selection"

SLOTS = {
    "your-world": ("16:00", "story/gary-story-president-of-six-flags"),
    "special-report": (
        "18:00",
        "story/liberal-and-conservative-publications-come-together-about-iraq",
    ),
    "oreilly-factor": ("20:00", "story/oreilly-interviews-ann-coulter"),
    "hannity-colmes": (
        "21:00",
        "transcript/transcript-arnold-schwarzenegger-town-hall-meeting",
    ),
    "on-the-record": ("22:00", "story/a-special-look-at-our-shows-set"),
    "fox-news-sunday": (
        "",
        "story/transcript-colin-powell-talks-wmd-on-fox-news-sunday",
    ),
}

EXAMPLES = {
    ("hannity-colmes", "2003-07-08"): "a-heated-debate",
    ("hannity-colmes", "2003-07-09"): "balancing-the-books",
    (
        "fox-news-sunday",
        "2003-06-08",
    ): "transcript-colin-powell-talks-wmd-on-fox-news-sunday",
    ("fox-news-sunday", "2003-04-13"): "transcript-gen-tommy-franks-on-fox-news-sunday",
}

TRANSITION = "story/fox-news-channel-to-launch-hannity-next-month"

ENDPOINTS = {
    "your-world": "story/why-2012-has-us-going-to-the-theaters",
    "oreilly-factor": "transcript/john-stossel-names-christmas-friendly-companies",
    "on-the-record": (
        "transcript/far-left-blogs-bash-bristol-palin-over-breakup-with-babys-father"
    ),
    "special-report": (
        "press/2019/01/fox-news-channel-signs-bret-baier-to-new-multi-year-contract"
    ),
    "fox-news-sunday": "media/chris-wallace-celebrates-fox-news-sunday-25-years",
    "hannity-colmes": TRANSITION,
    "hannity": TRANSITION,
}

FOX = "https://www.foxnews.com/"


def schedule():
    """A proxy for routine opportunities, including possible preemptions."""
    day = date(2003, 1, 1)
    while day.year < 2010:
        for show, (time, source) in SLOTS.items():
            weekdays = (6,) if show == "fox-news-sunday" else range(5)
            if day.weekday() not in weekdays:
                continue
            if show == "hannity-colmes" and day.year == 2009:
                if day < date(2009, 1, 12):
                    continue
                show, source = "hannity", TRANSITION
            example = EXAMPLES.get((show, day.isoformat()))
            yield (
                (day, show),
                {
                    "time_et": time,
                    "source": FOX + source,
                    "support": FOX + ENDPOINTS[show],
                    "example": FOX + "story/" + example if example else "",
                },
            )
        day += timedelta(days=1)


def recording_days(records):
    """Pool mapped aliases and preserve every ID including anonymous labels."""
    days = defaultdict(list)
    unknown = defaultdict(list)
    seen = set()
    for r in records:
        key = r["identifier"]
        if key in seen:
            raise ValueError(f"Repeated recording {key}")
        seen.add(key)
        day, show, name = r["date_eastern"], r["show_tag"], r["show"]
        if show:
            days[day, show].append((r["time_eastern"], key, name))
        else:
            unknown[day, name].append((r["time_eastern"], key, name))

    def pack(group):
        times, ids, labels = zip(*sorted(group), strict=True)
        return {
            "recordings": len(ids),
            "overnight_only": all(t < "06:00" for t in times),
            "time_et": "|".join(times),
            "identifiers": "|".join(ids),
            "stanford_labels": "|".join(sorted(set(labels))),
        }

    return (
        {k: pack(v) for k, v in days.items()},
        {k: pack(v) for k, v in unknown.items()},
    )


def classify(pages, example):
    """Keep raw matches, date flags and screening losses distinguishable."""
    timely = [r for r in pages if 0 <= r["publication_lag_days"] <= 30]
    usable = [r for r in timely if r["included"]]
    if example and not pages:
        state = "documented_omission"
    elif not pages:
        state = "no_page"
    elif not timely:
        state = "date_review"
    elif not usable:
        state = "screened_out"
    else:
        state = "represented"
    return {
        "status": state,
        "notice_pages": len(pages),
        "pages_lag_0_30": len(timely),
        "screened_lag_0_30": len(usable),
        "words_lag_0_30": sum(x["words"] for x in timely),
        "partial_pages_lag_0_30": sum(x["partial"] for x in timely),
        "tag_conflicts": sum(r["comparison"] == "conflict" for r in pages),
    }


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
