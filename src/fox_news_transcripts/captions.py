"""Compare whole recordings for date checks and caption blocks for extent."""

import csv
import gzip
import re
from datetime import date, datetime
from functools import lru_cache
from itertools import groupby, pairwise
from zoneinfo import ZoneInfo

import pyarrow.parquet as pq

from fox_news_transcripts.sources import DEST, ROOT, SCAN, read_csv, write_csv


def grams(text):
    """Five-word phrases ignore punctuation, case and line breaks."""
    tokens = re.findall("[a-z0-9]+", text.lower())
    return set(zip(*(tokens[i:] for i in range(5)), strict=False))


COMMON = {
    "the",
    "and",
    "to",
    "of",
    "a",
    "i",
    "in",
    "that",
    "it",
    "you",
    "is",
    "for",
    "on",
    "we",
    "he",
    "be",
    "this",
    "with",
    "are",
    "was",
}

BATCH = {"2012-04-05", "2012-04-19", "2012-05-31"}

EAST = ZoneInfo("America/New_York")


def metadata(raw, html):
    """Check video upload, copyright and transcript notice separately."""
    uploads = {
        str(datetime.fromisoformat(t).astimezone(EAST).date())
        for t in re.findall(r'"uploadDate":"([0-9T:Z+-]+)"', html)
        if t.endswith("Z") or re.search(r"[+-]\d\d:\d\d$", t)
    }
    years = set(re.findall(r"(?i)copyright (20\d\d)", raw))
    return "|".join(sorted(uploads)), "|".join(sorted(years))


def score(text, scores):
    """Search nearby evening broadcasts for the same text and a placebo week."""
    phrases = grams(text)
    same = max((n for n, d in scores if not d), default=None)
    other = max((n for n, d in scores if d), default=None)
    best = max(scores, default=(0, None))
    return {
        "phrases": len(phrases),
        "same": same,
        "other": other,
        "best_lag": best[1],
        "comparisons": len({d for _, d in scores}),
    }


def check(record):
    """Separate stronger broadcast evidence from website-only evidence."""
    if record["overlaps"]:
        return "overlap"
    day = record["air_date"]
    if (
        not day
        or record["show"] != "special-report"
        or record["published"] not in BATCH
    ):
        return "other_review"
    if date.fromisoformat(day).weekday() >= 5:
        return "weekend_review"
    threshold = max(100, 0.2 * record["phrases"])
    same = record["same"] or 0
    other = record["other"] or 0
    if other >= threshold:
        return "nearby_review"
    if same >= threshold and record["other"] is not None:
        return "caption_supported"
    if record["upload"] == day:
        return "video_date_only"
    if record["upload"]:
        return "upload_review"
    if record["copyright"] == day[:4]:
        return "year_only"
    return "unconfirmed"


BLOCKS = 20


def caption_stream(wanted):
    """Read local sources in a fixed order. Earlier copies take priority."""
    for name in ("captions", "show_sample"):
        for batch in pq.ParquetFile(ROOT / f"{name}.parquet").iter_batches(128):
            for r in batch.to_pylist():
                if r["identifier"] in wanted and r["text"]:
                    yield r["identifier"], r["text"], name
    csv.field_size_limit(32 * 1024**2)
    for file in [SCAN / "network_2014.csv.gz", *sorted(SCAN.glob("captions_*.csv.gz"))]:
        with gzip.open(file, "rt") as f:
            for r in csv.DictReader(f):
                if r["identifier"] in wanted and r["text"].strip():
                    yield r["identifier"], r["text"], file.name


def select():
    """Choose a single scheduled recording without looking at the page text."""
    eligible = {}
    for r in read_csv(DEST / "calendar.csv"):
        if r["recorded_in_slot"] != "1":
            continue
        hours = r["expected_hours_et"].split("|")
        for name, time in zip(
            r["identifiers"].split("|"), r["times_et"].split("|"), strict=True
        ):
            if time[:2] in hours:
                eligible[name] = (r["show"], r["date"], time)
    chosen = {}
    for name, text, source in caption_stream(eligible):
        show, day, time = eligible.pop(name)
        key = show, day
        if key not in chosen or (time, name) < chosen[key][:2]:
            chosen[key] = (time, name, source, text)
    return chosen


def blocks(text):
    """Split normalized caption words into twenty nearly equal consecutive blocks."""
    words = re.findall("[a-z0-9]+", text.lower())
    n = len(words)
    if n < 2000 or sum(w in COMMON for w in words) < 0.15 * n:
        return None
    cuts = [i * n // BLOCKS for i in range(BLOCKS + 1)]
    parts = [grams(" ".join(words[a:b])) for a, b in pairwise(cuts)]
    if len(set().union(*parts)) < 0.8 * (n - 4 * BLOCKS):
        return None
    return parts


def hits(parts, phrases):
    """Return shared phrase count and matched block positions."""
    shared = [p & phrases for p in parts]
    mask = "".join(
        "1" if len(s) >= max(10, len(p) * 0.1) else "0"
        for s, p in zip(shared, parts, strict=True)
    )
    return len(set().union(*shared)), mask


def evidence(phrases, same, other):
    """Withhold extent if the comparison date also matches materially."""
    shared, mask = hits(same, phrases)
    control, _ = hits(other, phrases)
    threshold = max(100, len(phrases) * 0.2)
    result = {
        "page_phrases": len(phrases),
        "shared": shared,
        "other_shared": control,
        "blocks": mask,
        "caption_coverage": None,
    }
    if control >= threshold:
        result["match"] = "ambiguous"
    elif shared < threshold:
        result["match"] = "weak"
    else:
        result.update(match="supported", caption_coverage=mask.count("1") / BLOCKS)
    return result


def measure(chosen):
    """Use one adjacent qualifying date per show as a negative comparison."""
    texts = {}
    for batch in pq.ParquetFile(DEST / "dated_dialogue.parquet").iter_batches(128):
        for r in batch.to_pylist():
            key = r["show"], str(r["air_date"])
            if key in chosen:
                texts.setdefault(key, []).append((r["text_id"], r["text"]))

    @lru_cache(maxsize=6)
    def parts(key):
        return blocks(chosen[key][-1])

    for _, group in groupby(sorted(chosen), key=lambda k: k[0]):
        previous = None
        for key in group:
            same = parts(key)
            if not same:
                continue
            control = previous
            previous = key
            if key not in texts or control is None:
                continue
            if (date.fromisoformat(key[1]) - date.fromisoformat(control[1])).days > 60:
                continue
            other = parts(control)
            _, name, source, caption = chosen[key]
            base = {
                "show": key[0],
                "air_date": key[1],
                "identifier": name,
                "source": source,
                "caption_words": len(caption.split()),
                "control_id": chosen[control][1],
            }
            combined = set()
            for tid, text in texts[key]:
                phrases = grams(text)
                result = evidence(phrases, same, other)
                if result["match"] == "supported":
                    combined.update(phrases)
                yield {**base, "text_id": tid, **result}
            if combined:
                yield {
                    **base,
                    "text_id": "",
                    "scope": "date",
                    **evidence(combined, same, other),
                }


def main():
    """Save measures separately so summary changes do not repeat the comparison."""
    rows = list(measure(select()))
    write_csv("caption_pages.csv", [r for r in rows if r["text_id"]], DEST)
    write_csv("caption_dates.csv", [r for r in rows if not r["text_id"]], DEST)


if __name__ == "__main__":
    main()
