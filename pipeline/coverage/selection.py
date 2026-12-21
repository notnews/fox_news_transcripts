"""Build a pre-2010 schedule proxy and a separate observed Stanford recording frame."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pyarrow.parquet as pq

ROOT = Path("data/pile")
OUT = Path("data/audit/selection")
# Contemporary schedule announcements, not verification of individual airings.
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


def write(name, fields, rows):
    """Emit headers even for a future empty gap list."""
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def file_hash(path):
    """Identify the exact version of a local input or output."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    """Freeze the independent keys before inspecting the transcript tables."""
    OUT.mkdir(exist_ok=True, parents=True)
    files = [
        "recordings.parquet",
        "programs.parquet",
        "transcripts.parquet",
        "screen.csv",
    ]
    hashes = {name: file_hash(ROOT / name) for name in files}
    schedule_days = dict(schedule())
    cols = ["date_eastern", "show_tag", "show", "identifier", "time_eastern"]
    recorded, unknown = recording_days(
        pq.read_table(ROOT / files[0], columns=cols).to_pylist()
    )
    if schedule_days.keys() & recorded.keys():
        raise ValueError("Choose a frame explicitly for overlapping show dates")
    frames = {"schedule": schedule_days, "recorded": recorded}
    fields = ["basis", "date", "show"]
    for basis, frame in frames.items():
        write(
            basis + "_days.csv",
            fields + list(next(iter(frame.values()))),
            (
                {"basis": basis, "date": day, "show": show, **info}
                for (day, show), info in sorted(frame.items())
            ),
        )
    write(
        "unmapped.csv",
        ["date", "raw_show", *next(iter(unknown.values()))],
        (
            {"date": day, "raw_show": name, **v}
            for (day, name), v in sorted(unknown.items())
        ),
    )
    with (ROOT / files[3]).open() as f:
        flags = {r["url"]: r["included"] == "True" for r in csv.DictReader(f)}
    notice = {
        r["url"]: r["notice"]
        for r in pq.read_table(ROOT / files[2], columns=["url", "notice"]).to_pylist()
    }
    if len(flags) != 22503 or flags.keys() != notice.keys():
        raise ValueError("V3.1 URL inputs differ")
    grouped = defaultdict(list)
    cols = [
        "url",
        "notice_show",
        "air_date",
        "publication_lag_days",
        "words",
        "comparison",
    ]
    links = []
    for row in pq.read_table(ROOT / files[1], columns=cols).to_pylist():
        day, show, url = row["air_date"], row["notice_show"], row["url"]
        key = (day, show)
        row.update(included=flags.pop(url), partial=notice[url] == "partial")
        basis = next((b for b, frame in frames.items() if key in frame), "")
        if basis:
            grouped[key].append(row)
        row["basis"] = basis
        links.append(row)
    if flags:
        raise ValueError("Unaccounted pages")
    write("pages.csv", list(links[0]), sorted(links, key=lambda r: r["url"]))
    gaps = []
    outcomes = []
    months = defaultdict(Counter)
    for basis, frame in frames.items():
        for (day, show), info in sorted(frame.items()):
            metrics = classify(grouped.get((day, show), []), info.get("example"))
            outcomes.append({"basis": basis, "date": day, "show": show, **metrics})
            if metrics["status"] != "represented":
                gaps.append(
                    {
                        **outcomes[-1],
                        "time_et": info["time_et"],
                        "identifiers": info.get("identifiers", ""),
                        "example": info.get("example", ""),
                        "urls": "|".join(
                            sorted(x["url"] for x in grouped.get((day, show), []))
                        ),
                    }
                )
            month = months[basis, day.isoformat()[:7], show]
            month["days"] += 1
            month[metrics["status"]] += 1
            month["any_notice"] += int(metrics["notice_pages"] > 0)
            month["any_timely"] += int(metrics["pages_lag_0_30"] > 0)
    columns = list(outcomes[0])
    write("coverage.csv", columns, outcomes)
    write("gaps.csv", [*columns, "time_et", "identifiers", "example", "urls"], gaps)
    measures = [
        "days",
        "any_notice",
        "any_timely",
        "represented",
        "documented_omission",
        "no_page",
        "date_review",
        "screened_out",
    ]
    write(
        "monthly.csv",
        ["basis", "month", "show", *measures],
        (
            {"basis": b, "month": m, "show": s, **{k: counts[k] for k in measures}}
            for (b, m, s), counts in sorted(months.items())
        ),
    )
    outputs = [
        "schedule_days.csv",
        "recorded_days.csv",
        "unmapped.csv",
        "coverage.csv",
        "gaps.csv",
        "pages.csv",
        "monthly.csv",
    ]
    manifest = {
        "release": "10.5281/zenodo.25403767",
        "inputs": hashes,
        "outputs": {k: file_hash(OUT / k) for k in outputs},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with ZipFile(OUT / "selection_baseline.zip", "w", compression=ZIP_DEFLATED) as z:
        for name in [*outputs, "manifest.json"]:
            z.write(OUT / name, name)
        for path in [
            "audit/selection.md",
            "pipeline/coverage/selection.py",
            "tests/test_selection.py",
        ]:
            z.write(path)


if __name__ == "__main__":
    main()
