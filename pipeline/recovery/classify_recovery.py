"""Screen historical Fox URLs without inferring a broadcast from the URL."""

import re
from datetime import UTC, datetime

import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.baseline.dialogue import screen
from pipeline.baseline.pile import BAD, FOOT, TURN, digest
from pipeline.baseline.shows import identify
from pipeline.baseline.text_quality import windows
from pipeline.recovery.recovery import OUT
from pipeline.recovery.search_markers import strip_markers

EXTRA = {
    "glenn-beck": "glenn beck",
    "big-story": "big story with john gibson",
    "fox-news-watch": "fox news watch",
    "beltway-boys": "beltway boys",
    "at-large": "at large with geraldo rivera",
    "the-edge": "the edge with paula zahn",
}
STAMP = re.compile(
    r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)\.? (\d{1,2}),? (\d{4})\b",
    re.IGNORECASE,
)
NOTICE = re.compile(
    r"\b(?:transcript(?:ion)?|transcribed excerpt|"
    r"transcripted excerpt|excerpt(?= from))\b",
    re.IGNORECASE,
)
PROMO = re.compile(
    r"\*?click here for the Political Grapevine|click here to see Part \d .{1,120}|"
    r"click here to order .{1,160}transcript.{0,90}|"
    r"click here to order the entire transcript .{0,130}|"
    r"(?:— |\u2013 |- )?watch .{1,120}\bET on Fox News Channel[.!]?|"
    r"watch the interview: click here|\[for more information .{1,200}\]|"
    r"(?:— |\u2013 |- )?watch .{1,150}\b(?:ET|EST|EDT)\b[.!]?|"
    r"for more information and exclusive content related to .{0,100}foxnewswatch",
    re.IGNORECASE,
)
SITE = re.compile(
    r"(?im)^(?:click here|subscribe to|copyright|all rights reserved|"
    r"this is a rush transcript|this article was written by fox news staff|"
    r"content and programming copyright|copy: content|watch .+?\bET\b)"
)


def notice_info(prefix):
    """Use only the opening notice, never a show mentioned during the interview."""
    intro = next((line for line in prefix.splitlines() if NOTICE.search(line)), "")
    if not intro:
        return None, None
    notice = NOTICE.sub("transcript", intro, count=1)
    title = " ".join(re.findall("[a-z0-9]+", notice.lower()))
    shows = {k for k, v in EXTRA.items() if v in title}
    if re.match(
        r"^(?:this is a rush )?transcript from (?:the )?first 100(?: days)? [a-z]+ \d",
        title,
    ):
        shows.add("the-first-100-days")
    if show := identify(notice):
        shows.add(show)
    dates = set()
    normalized = re.sub(r"([a-zA-Z]+), (\d{1,2}) (\d{4})\b", r"\1 \2, \3", intro)
    normalized = re.sub(r"\b(\d{1,2})(?:st|nd|rd|th)(?=, \d{4}\b)", r"\1", normalized)
    for month, day, year in STAMP.findall(normalized.replace(" ,", ",")):
        try:
            dates.add(
                datetime.strptime(f"{month[:3]} {day} {year}", "%b %d %Y")
                .replace(tzinfo=UTC)
                .date()
            )
        except ValueError:
            return None, None
    return (
        shows.pop() if len(shows) == 1 else None,
        dates.pop() if len(dates) == 1 else None,
    )


def beck_exchange(text):
    """Separate host monologues with clip inserts from likely exchanges."""
    in_clip = False
    for line in text.splitlines():
        if re.match(r"^\(BEGIN .{0,30}CLIP", line):
            in_clip = True
        elif re.match(r"^\(END .{0,30}CLIP", line):
            in_clip = False
        elif not in_clip and (turn := TURN.match(line)) and not BAD.match(line):
            speaker = turn[0].partition(",")[0].strip(" :")
            if speaker not in {"GLENN BECK", "BECK", "CROWD", "HOST"}:
                return True
    return False


def classify(row):
    """Require a dated show, plausible publication lag and distinct speaker labels."""
    raw = row["raw"] or ""
    # Old markup splits "Content" around an inline tag or opens a parenthesis
    # immediately before the rights statement.
    footer = re.search(r"(?im)^\(? *C *ontent and programming copyright", raw)
    matches = [m for m in (footer, FOOT.search(raw, max(0, len(raw) - 1800))) if m]
    foot = min(matches, key=lambda m: m.start(), default=None)
    body = raw[: foot.start()].strip() if foot else raw
    turns = [m for m in TURN.finditer(body) if not BAD.match(m[0])]
    start = turns[0].start() if turns else len(body)
    prefix = body[:start].strip()
    show, day = notice_info(prefix[:650])
    # An unlabeled introduction may precede the first recognized speaker.
    # Preserve it, including complete video clips, after the notice paragraph.
    if show:
        notice = next(line for line in prefix.splitlines() if NOTICE.search(line))
        start = prefix.index(notice) + len(notice)
        prefix = body[:start]
    text = body[start:].strip()
    promos = [line for line in text.splitlines() if PROMO.fullmatch(line)]
    text = "\n".join(line for line in text.splitlines() if line not in promos)
    text, markers = strip_markers(text)
    grams = list(windows(text))
    repeated = 1 - len(set(grams)) / max(1, len(grams)) if grams else 0
    text, reasons = screen(text, {"repeated_fraction": repeated, "overlap_fraction": 0})
    lag = (row["published"] - day).days if row["published"] and day else None
    if row["status"] != 200:
        state = "http_" + str(row["status"])
    elif not raw or row["canonical"] != "https://www.foxnews.com" + row["url"]:
        state = "source_review"
    elif not show:
        state = "no_program"
    elif start > 650 or len(text.split()) < 40 or len({m[0] for m in turns}) < 2:
        state = "boundary_review"
    elif (
        reasons
        or SITE.search(text)
        or re.search(
            r"(?i)all rights reserved|copyright \d{4}|legal transcript for purposes",
            text,
        )
    ):
        state = "quality_review"
    elif (
        not day
        or lag is None
        or not 0 <= lag <= 30
        or (show == "fox-news-sunday" and day.weekday() != 6)
    ):
        state = "date_review"
    elif not 2003 <= day.year <= 2024:
        state = "outside_period"
    elif show == "glenn-beck" and not beck_exchange(text):
        state = "host_or_clips"
    else:
        state = "candidate"
    return {
        "url": row["url"],
        "published": row["published"],
        "notice_show": show,
        "air_date": day,
        "publication_lag_days": lag,
        "state": state,
        "prefix": prefix[:650],
        "words": len(text.split()),
        "text": text,
        "text_id": digest(text),
        "sha256": row["sha256"],
        "quality": "|".join(reasons),
        "search_markers": markers,
        "removed_promos": "\n".join(promos),
        "turns": len(turns),
    }


def main(out=OUT):
    """Keep all outcomes for inspection before comparing texts."""
    rows = pq.read_table(out / "sources.parquet").to_pylist()
    table = pa.Table.from_pylist([classify(r) for r in rows])
    pq.write_table(table, out / "classified.parquet")


if __name__ == "__main__":
    main()
