"""Compare the program named in each notice with Fox tags and Stanford dates."""

import csv
import re
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path("data/pile")

# Map explicit names only. Distinct programs with the same host stay separate.
NAMES = {
    "hannity-colmes": ("hannity colmes", "hannity and colmes"),
    "hannity": ("hannity",),
    "oreilly-factor": ("o reilly factor", "oreilly factor"),
    "the-five": ("the five",),
    "special-report": ("special report",),
    "on-the-record": ("on the record",),
    "your-world": ("your world",),
    "fox-news-sunday": ("fox news sunday",),
    "ingraham-angle": ("ingraham angle",),
    "the-story": ("the story",),
    "tucker-carlson-tonight": ("tucker carlson tonight",),
    "journal-editorial-report": ("journal editorial report",),
    "media-buzz": ("media buzz", "mediabuzz"),
    "sunday-morning-futures": ("sunday morning futures",),
    "gutfeld": ("gutfeld",),
    "the-greg-gutfeld-show": ("greg gutfeld show",),
    "life-liberty-levin": ("life liberty levin", "life liberty and levin"),
    "justice-with-judge-jeanine": ("justice with judge jeanine",),
    "watters-world": ("watters world", "watters s world"),
    "the-fox-news-specialists": ("fox news specialists",),
    "the-next-revolution": ("next revolution",),
    "the-kelly-file": ("kelly file",),
    "fox-news-night": ("fox news at night", "fox news night"),
}


REPORT_SOURCE = re.compile(
    r"\btranscript(?:ion)?(?: is)? (?:of|from|on) (?:the )?"
    r"(?:[a-z]+ [0-9]{1,2} [0-9]{4} edition of )?(?:the )?"
    r"fox report(?: weekend| saturday| sunday)?(?: |$)"
)


def report_source(prefix):
    """Require a source attribution, excluding quotes inside other shows."""
    intro = re.split(
        r"(?i)begin (?:video|audio|clip)|this copy|edited for clarity",
        prefix[:650],
        maxsplit=1,
    )[0]
    intro = re.sub("[^a-z0-9]+", " ", intro.lower()).strip()
    return bool(
        REPORT_SOURCE.search(intro)
        or (
            re.search(
                r"\bon (?:the )?fox report with (?:shepard smith|jon scott)\b", intro
            )
            and "below is a transcript of their conversation" in intro
        )
    )


def identify(prefix):
    """Retain ambiguity instead of taking the first familiar host name."""
    notice = prefix.lower().partition("transcript")[2][:180]
    notice = notice.split("this copy")[0].split("edited for clarity")[0]
    title = " " + re.sub("[^a-z0-9]+", " ", notice) + " "
    found = {
        k for k, names in NAMES.items() if any(" " + n + " " in title for n in names)
    }
    if report_source(prefix):
        found.add("fox-report")
    if "hannity-colmes" in found:
        found.discard("hannity")
    if "the-greg-gutfeld-show" in found:
        found.discard("gutfeld")
    return found.pop() if len(found) == 1 else None


def main():
    """Use one row per web text and distinct local dates for coverage."""
    dates = defaultdict(set)
    slots = defaultdict(list)
    airings = defaultdict(list)
    for r in pq.read_table(ROOT / "recordings.parquet").to_pylist():
        show = r["show_tag"]
        if not show:
            continue
        day = r["date_eastern"]
        dates[show, day.year].add(day)
        slots[show, day.year, r["time_eastern"]].append(day)
        airings[show, day].append(r["identifier"])
    rows = []
    pages = defaultdict(list)
    by_day = defaultdict(list)
    fields = ["url", "show_tag", "air_date", "prefix", "words", "publication_lag_days"]
    for row in pq.read_table(ROOT / "transcripts.parquet", columns=fields).to_pylist():
        show = identify(row.pop("prefix"))
        tag = row["show_tag"]
        if tag == "your-world-cavuto":
            tag = "your-world"
        day = row["air_date"]
        if not show:
            status = "unresolved"
        elif not tag:
            status = "missing_tag"
        elif show == "hannity-colmes" and tag == "hannity":
            status = "shared_tag"
        else:
            status = "agree" if show == tag else "conflict"
        row.update(
            notice_show=show,
            comparison=status,
            recording_ids=sorted(airings.get((show, day), [])),
        )
        rows.append(row)
        if day and show:
            pages[show, day.year].append(row)
            by_day[show, day].append(row)
    pq.write_table(
        pa.Table.from_pylist(rows), ROOT / "programs.parquet", compression="zstd"
    )
    with (ROOT / "show_year.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "notice_show",
                "year",
                "pages",
                "words",
                "long_pages",
                "tag_conflicts",
                "web_dates",
                "recorded_dates",
                "both",
                "web_only",
                "recorded_only",
            ]
        )
        for key in sorted(set(pages) | set(dates)):
            group = pages[key]
            web = {r["air_date"] for r in group}
            recorded = dates[key]
            writer.writerow(
                [
                    *key,
                    len(group),
                    sum(r["words"] for r in group),
                    sum(r["words"] >= 5000 for r in group),
                    sum(r["comparison"] == "conflict" for r in group),
                    len(web),
                    len(recorded),
                    len(web & recorded),
                    len(web - recorded),
                    len(recorded - web),
                ]
            )
    with (ROOT / "show_slots.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "notice_show",
                "year",
                "time_eastern",
                "recordings",
                "recorded_dates",
                "web_overlap_dates",
            ]
        )
        for (show, year, time), days in sorted(slots.items()):
            writer.writerow(
                [
                    show,
                    year,
                    time,
                    len(days),
                    len(set(days)),
                    sum((show, d) in by_day for d in set(days)),
                ]
            )


if __name__ == "__main__":
    main()
