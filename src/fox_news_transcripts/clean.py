"""Extract dialogue and flag repeated or nonbroadcast text."""

import hashlib
import re
from datetime import UTC, datetime
from itertools import islice

from bs4 import BeautifulSoup

NOTICE = re.compile(
    r"^(?:[A-Z][a-z]{2,4}\. \d+, \d{4} \S )?"
    r"(?:this is|the following is) (?:a |an |the )?"
    r"(?:(rush|partial|full|complete) )?transcript\b",
    re.IGNORECASE,
)

SHORT_DATE = re.compile(
    r"\b(Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\.? (\d{1,2}, \d{4})\b"
)

DATE = re.compile(r"\b([A-Z][a-z]+ \d{1,2}, \d{4})\b")

FOOT = re.compile(
    r"(?im)<?(?:copy: *)?content and\s+programming copyright"
    r"|^(?:transcription )?copyright \d{4} voxant"
    r"|^this article was written by fox news staff\."
)

TURN = re.compile(
    r'(?m)^(?:"FOX NEWS SUNDAY" HOST CHRIS WALLACE|'
    r"[A-Z][A-Z .,()&\u2019'\u201c\u201d\"/-]{1,75}"
    r"|[A-Z][a-z\u2019'-]+(?: [A-Z][A-Za-z\u2019'.-]+){1,4}(?:, [A-Za-z .'-]+)?)"
    r"(?: \((?:on camera|voice-over|voice over)\))?[ ]*:"
)

BAD = re.compile(
    r"(?i)^(?:watch |read |click |video:|copyright|disclaimer|update:"
    r"|copy:|source:|note:|advertisement)"
)

VARIANT = re.compile(
    r"^.{0,65}?\b(rush(?:ed)?|partial|full) transcript (?:from|of)\b", re.IGNORECASE
)

RECAP = re.compile(
    r"cost of freedom recap.{0,500}?must take responsibility for their own "
    r"investment decisions\b\.?",
    re.IGNORECASE | re.DOTALL,
)

MONO = (
    "gregs-monologue",
    "talking-points",
    "off-the-record",
    "common-sense",
    "hannitys-monologue",
)


def digest(text):
    """Identify identical text across URLs, ignoring layout."""
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()


def clean(raw, path, tag):
    """Return the dialogue and preserve every removed boundary separately."""
    if raw.lstrip().lower().startswith(("<!doctype", "<html")):
        raw = BeautifulSoup(raw, "html.parser").get_text("\n", strip=True)
    text = re.sub(r"[ \t\xa0]+", " ", raw).strip()
    text = re.sub(r"\n+: ", ": ", text)
    notice = NOTICE.match(" ".join(text[:300].split()))
    if path == "transcript" and not notice:
        notice = VARIANT.match(" ".join(text[:300].split()))
    fallback = "review" if path == "transcript" else "other"
    if any(t in tag for t in MONO):
        fallback = "commentary"
    foot = FOOT.search(text, max(0, len(text) - 1800))
    body = text[: foot.start()].strip() if foot else text
    if "/shows/cost-of-freedom" in tag and (warning := RECAP.search(body[:700])):
        recap = body[warning.end() :].strip()
        labels = {m[0] for m in TURN.finditer(recap) if not BAD.match(m[0])}
        if len(labels) >= 2 and len(recap.split()) >= 40:
            return (
                "recap",
                recap,
                body[: warning.end()],
                text[len(body) :].strip(),
                None,
                None,
            )
    matches = (m for m in TURN.finditer(body) if not BAD.match(m[0]))
    turns = list(islice(matches, 2))
    # Some Cavuto interviews have no notice. Require corroboration from
    # the tag, opening host credit, transcription footer and repeated turns.
    interview = (
        tag == "/category/shows/your-world-cavuto/interviews"
        and path == "transcript"
        and not notice
        and foot is not None
        and re.match(r"^NEIL CAVUTO, HOST OF", body)
        and len(re.findall(r"(?m)^CAVUTO:", body)) >= 2
        and any(not t[0].startswith(("NEIL CAVUTO", "CAVUTO")) for t in turns)
    )
    if not (notice or interview) or len(turns) < 2:
        return (fallback, raw, "", "", None, None)
    first = turns[0].start()
    # The opening can contain spoken words before the first labeled speaker.
    end = re.search(r"(?i)may be updated\s*\.", body[:first])
    # Late labels can follow a host's unlabeled opening. Keep the speech
    # only when the notice has an unambiguous end and labels vary.
    if first > 650 and (
        not notice
        or not end
        or end.end() > 400
        or not any(m[0] != turns[0][0] for m in turns[1:] + list(matches))
    ):
        return (fallback, raw, "", "", None, None)
    if end and notice:
        first = end.end()
        ad = re.match(
            r'(?is)\s*watch\s+[^!]{1,180}?(?:\bET[.!]|Factor!["\u201d]?)',
            body[first : turns[0].start()],
        )
        if ad:
            first += ad.end()
    prefix = body[:first].strip()
    speech = body[first:].strip()
    if len(speech.split()) < 40:
        return ("review", raw, "", "", None, None)
    intro = " ".join(prefix.split())
    found = DATE.search(intro)
    day = None
    try:
        if found:
            day = datetime.strptime(found[1], "%B %d, %Y").replace(tzinfo=UTC).date()
        elif short := SHORT_DATE.search(intro):
            stamp = f"{short[1][:3]} {short[2]}"
            day = datetime.strptime(stamp, "%b %d, %Y").replace(tzinfo=UTC).date()
    except ValueError:
        day = None
    label = (notice[1] or "unspecified").lower() if notice else None
    return (
        "dialogue",
        speech,
        prefix,
        text[len(body) :].strip(),
        day,
        "rush" if label == "rushed" else label,
    )


PROMO = re.compile(
    r"^(?:•\s*)?click here to (?:watch|read|visit|see|view|listen|get)\b.{0,180}$",
    re.IGNORECASE,
)

RUSH_NOTICE = re.compile(
    r"this is a rush transcript(?: from .{1,140}?)?\. this copy may not "
    r"be in its final form and may be updated\.",
    re.IGNORECASE,
)


def screen(text, quality):
    """Remove complete website-only lines. Retain spoken references to websites."""
    lines = []
    for line in text.splitlines():
        if PROMO.fullmatch(line.strip()) or RUSH_NOTICE.fullmatch(line.strip()):
            if lines and lines[-1].strip() == "•":
                lines.pop()
            continue
        lines.append(line)
    result = "\n".join(lines).strip()
    reasons = []
    if float(quality["repeated_fraction"]) >= 0.1:
        reasons.append("internal_repetition")
    if float(quality["overlap_fraction"] or 0) >= 0.8:
        reasons.append("cross_page_overlap")
    if "this is a rush transcript" in result.lower():
        reasons.append("embedded_notice")
    if "Copyright 2013 CQ-Roll Call" in result:
        reasons.append("copyright_footer")
    return result, reasons


TOKEN = re.compile(rb"[a-z0-9]+")

BOILER = re.compile(
    r"(?:click here|subscribe to|fox news app|all rights reserved|"
    r"may be updated\.|copyright \d{4}|this is a rush transcript)",
    re.IGNORECASE,
)


def windows(text):
    """Use normalized eight-word sequences, as in the same-day screen."""
    tokens = TOKEN.findall(text.lower().encode())
    return zip(*(tokens[i:] for i in range(8)), strict=False)


MARKER = re.compile(r"[ \n]?\( *search *\)")


def strip_markers(text):
    """Keep a word separator when a marker directly precedes another word."""

    def replace(match):
        following = text[match.end() : match.end() + 1]
        if following.isalnum():
            # One archived link splits the newspaper name mid-word.
            if text[: match.start()].endswith("The Global & Mai") and following == "l":
                return ""
            return " "
        return ""

    return MARKER.subn(replace, text) if "search" in text else (text, 0)
