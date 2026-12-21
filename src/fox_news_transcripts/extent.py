"""Distinguish explicit notices from inferred program extent."""

import re

OPEN = re.compile(
    r"\b(?:welcome to|good evening|tonight on|coming up tonight|"
    r"we begin tonight|we start tonight|this is the five)\b",
    re.IGNORECASE,
)

CLOSE = re.compile(
    r"\b(?:thanks? (?:you )?for watching|thank you for watching|"
    r"see you (?:back here |all )?(?:tomorrow|next)|"
    r"that.s (?:it|all) for (?:us|tonight|today)|starts right now|"
    r"take it from here|good night|goodnight)\b",
    re.IGNORECASE,
)

BREAK = re.compile(
    r"\b(?:welcome back|back with us|we.re back|after the break|"
    r"when we (?:come back|return))\b",
    re.IGNORECASE,
)


def notice(prefix):
    """Preserve the wording without interpreting rush or full as episode scope."""
    line = " ".join((prefix or "").split())[:230]
    match = re.search(
        r"\b(?:(rush(?:ed)?|partial|complete|full) transcript|"
        r"(?:transcribed |transcripted )?(excerpt)\b|transcript(?:ion)?\b)",
        line,
        re.IGNORECASE,
    )
    if not match:
        return "unclassified", line
    return (match[1] or match[2] or "unspecified").lower().replace(
        "rushed", "rush"
    ), line


def scope(page, text, match):
    """Use direct notices first and infer scope only with supporting evidence."""
    opening = bool(OPEN.search(text[:700]))
    closing = bool(CLOSE.search(text[-700:]))
    transitions = len(BREAK.findall(text))
    notice = page["notice_opening"].split("Click here")[0]
    fraction = match.get("caption_coverage", "")
    if re.search(r"\binterview\b", notice, re.IGNORECASE):
        label, reason = "interview", "notice"
    elif page["explicit_excerpt"] == "1":
        label, reason = "segment", "notice"
    elif fraction and float(fraction) <= 0.4:
        label, reason = "segment", "limited_caption_overlap"
    elif (
        fraction
        and float(fraction) >= 0.8
        and opening
        and closing
        and match["blocks"][0] == match["blocks"][-1] == "1"
        and int(match["caption_words"]) >= 4000
    ):
        label, reason = "substantially_complete", "captions_and_boundaries"
    elif fraction and float(fraction) >= 0.5 and transitions >= 2:
        label, reason = "multiple_segments", "captions_and_transitions"
    else:
        label, reason = "unknown", "insufficient"
    return {
        "has_program_opening": int(opening),
        "has_program_closing": int(closing),
        "transition_cues": transitions,
        "extent": label,
        "extent_evidence": reason,
        "caption_match": match.get("match", "unchecked"),
        "caption_coverage": fraction,
    }
