"""Identify programs, dates and types of dialogue from website evidence."""

import re
from collections import Counter
from datetime import UTC, date, datetime
from itertools import pairwise

from fox_news_transcripts.clean import (
    BAD,
    FOOT,
    TURN,
    digest,
    screen,
    strip_markers,
    windows,
)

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


CLIP = re.compile(
    r"^\s*[\[(](BEGIN|END) (?:[A-Z ]{0,30}CLIPS?|VIDEOTAPE)\b", re.IGNORECASE
)

ROLE = re.compile(r"\s*\([^)]*\)\s*")

GENERIC = re.compile(
    r"^(?:UNIDENTIFIED|UNKNOWN|CROWD|AUDIENCE|ANNOUNCER|HOST|REPORTER|"
    r"VOICE|TRANSLATOR|MALE|FEMALE|MAN|WOMAN)\b"
)


def evidence(text):
    """Fold full and abbreviated labels to their last name-like token."""
    outside = []
    all_names = []
    generic = 0
    labels = set()
    clip_words = 0
    opened = False
    unbalanced = False
    turns = 0
    for line in text.splitlines():
        if event := CLIP.match(line):
            begin = event[1].lower() == "begin"
            if opened == begin:
                unbalanced = True
            opened = begin
            continue
        if opened:
            clip_words += len(line.split())
        # A backtick in O`REILLY and quoted aliases like "TIFFANY" are
        # printing conventions. Leave the original dialogue untouched.
        label_line = line.replace("`", "'").replace('"', "")
        if not (match := TURN.match(line) or TURN.match(label_line)) or BAD.match(line):
            continue
        turns += 1
        original = match[0].rstrip(": ").upper()
        labels.add(original)
        head = ROLE.sub("", original.split(",")[0]).strip()
        if not head or GENERIC.match(head):
            generic += 1
            continue
        token = re.sub("[^A-Z]", "", head.split()[-1])
        if token:
            all_names.append(token)
            if not opened:
                outside.append(token)
    changes = sum(a != b for a, b in pairwise(outside))
    full_changes = sum(a != b for a, b in pairwise(all_names))
    if not full_changes:
        status = "generic_or_single" if generic else "no_name_change"
    elif opened or unbalanced:
        status = "clip_boundary_review"
    elif not changes:
        status = "changes_with_recordings_only"
    elif changes == 1:
        status = "one_change"
    else:
        status = "multiple_changes"
    return {
        "status": status,
        "labels": len(labels),
        "turns": turns,
        "all_changes": full_changes,
        "generic_labels": generic,
        "unbalanced_markers": opened or unbalanced,
        "outside_tokens": len(set(outside)),
        "outside_changes": changes,
        "clip_words": clip_words,
        "first_tokens": "|".join(dict.fromkeys(all_names))[:150],
    }


def repeated(text):
    """Require two recurring named labels outside marked clips."""
    names = Counter()
    inside = False
    for line in text.splitlines():
        if event := CLIP.match(line):
            inside = event[1].lower() == "begin"
        if inside or BAD.match(line) or not (match := TURN.match(line)):
            continue
        name = ROLE.sub("", match[0].rstrip(": ").split(",")[0]).strip().upper()
        if name and not GENERIC.match(name):
            token = re.sub("[^A-Z]", "", name.split()[-1])
            if token:
                names[token] += 1
    return "|".join(k for k, v in names.most_common() if v >= 2)


def queue(row):
    """Separate overlap, speaker and dating uncertainties."""
    if row["matches"]:
        return "overlap"
    if row["unbalanced"] or "|" not in row["recurring"]:
        return "speaker_review"
    if row["notice_show"] and row["notice_date"]:
        return "notice_review"
    return "undated_review"


def excerpt(r):
    """Check the first line independently of the discovery snippet."""
    header, _, body = r["text"].partition("\n")
    show, day = notice_info(header)
    published = date.fromisoformat(r["published"])
    if (
        r["tag"] != "fox-news-sunday"
        or show != r["tag"]
        or not day
        or day.weekday() != 6
        or not 2003 <= day.year <= 2024
        or not 0 <= (published - day).days <= 30
        or not header.startswith("The following is a ")
        or not body.startswith(
            ("CHRIS WALLACE,", '"FOX NEWS SUNDAY" GUEST HOST BRIT HUME')
        )
        or SITE.search(body)
    ):
        return None
    text, markers = strip_markers(re.sub(r"\n+: ", ": ", body).strip())
    grams = list(windows(text))
    fraction = 1 - len(set(grams)) / max(len(grams), 1) if grams else 0
    text, reasons = screen(text, {"repeated_fraction": fraction, "overlap_fraction": 0})
    info = evidence(text)
    if (
        reasons
        or info["outside_changes"] < 5
        or info["unbalanced_markers"]
        or "|" not in repeated(text)
        or len(text.split()) < 40
    ):
        return None
    return {
        "url": r["url"],
        "source": "additional",
        "notice_show": show,
        "air_date": day,
        "published_date": published,
        "comparison": None,
        "search_markers": markers,
        "words": len(text.split()),
        "text_id": digest(text),
        "text": text,
    }


KELLY = "the-kelly-file"

REPORT = "fox-report"


def core(row):
    """Use common start hours as sensitivity checks, without inferring premieres."""
    hours = {t[:2] for t in row["times_et"].split("|") if t}
    weekday = date.fromisoformat(row["date"]).weekday()
    if row["show"] == REPORT:
        return bool(int(row["vanderbilt_segments"]) or hours & {"18", "19"})
    if row["show"] == "fox-news-watch":
        return weekday == 5 and bool(hours & {"14", "15"})
    return weekday < 5 and ("21" if row["show"] == KELLY else "17") in hours


def supported(text):
    """Require an opening Kelly host credit or a guest host naming the show."""
    intro = text.upper()[:2400]
    if re.search(r"(?m)^(NEIL CAVUTO|SEAN HANNITY), HOST:", intro):
        return False
    return bool(
        re.search(r"(?m)^MEGYN KELLY, (?:FOX (?:NEWS )?)?(?:HOST|ANCHOR)\b", intro)
        or ("GUEST HOST" in intro and "KELLY FILE" in intro)
    )


def passes(shared, size, runner_up):
    """Require substantial phrase overlap and separation from alternatives."""
    return (
        shared >= 100 and shared * 5 >= size and (shared - runner_up) * 100 >= 15 * size
    )
