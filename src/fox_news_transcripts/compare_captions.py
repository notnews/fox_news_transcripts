"""Compare every linked caption version with UCLA on two dates."""

import re
from collections import defaultdict
from datetime import date, timedelta

import pyarrow.parquet as pq
from rapidfuzz.distance import LCSseq

from fox_news_transcripts.captions import COMMON, grams
from fox_news_transcripts.inventory import DEST, FILES, fingerprint, observations
from fox_news_transcripts.sources import read_csv, write_csv


def linked(rows):
    """Retain only unambiguous UCLA show-dates for phrase comparisons."""
    groups = defaultdict(list)
    for r in rows:
        if (
            r["in_slot"] == "1"
            and r["status"] == "text"
            and r["clock_check"] in {"same_hour", "same_minute"}
        ):
            groups[r["show"], r["date"]].append(r["filename"])
    return {k: v[0] for k, v in groups.items() if len(v) == 1}


def ucla_text(filenames):
    """Read only relevant payloads and preserve cue order."""
    texts = {}
    for month in sorted({name[:7] for name in filenames}):
        chunks = defaultdict(list)
        path = DEST / "parsed" / month / "cues.parquet"
        for batch in pq.ParquetFile(path).iter_batches(columns=["source_path", "text"]):
            data = batch.to_pydict()
            for name, body in zip(data["source_path"], data["text"], strict=True):
                if name in filenames and body.strip():
                    chunks[name].append(body)
        texts.update({k: " ".join(v) for k, v in chunks.items()})
    return texts


def alignment(current, previous, archive):
    """Measure ordered overlap even when individual errors break entire phrases."""
    left = re.findall("[a-z0-9]+", current.lower())
    right = re.findall("[a-z0-9]+", archive.lower())
    prior = re.findall("[a-z0-9]+", previous.lower()) if previous is not None else None
    return {
        "ucla_tokens": len(left),
        "archive_tokens": len(right),
        "ucla_common": sum(word in COMMON for word in left),
        "archive_common": sum(word in COMMON for word in right),
        "ordered_matches": LCSseq.similarity(left, right),
        "prior_tokens": len(prior) if prior is not None else "",
        "prior_ordered_matches": (
            LCSseq.similarity(prior, right) if prior is not None else ""
        ),
    }


def comparison(current, previous, archive):
    """Count unique phrases. A missing prior week cannot be scored as zero."""
    target = grams(current)
    other = grams(previous) if previous is not None else None
    candidate = grams(archive)
    return {
        "ucla_phrases": len(target),
        "archive_phrases": len(candidate),
        "shared": len(target & candidate),
        "prior_phrases": len(other) if other is not None else "",
        "prior_shared": len(other & candidate) if other is not None else "",
        **alignment(current, previous, archive),
    }


def matches():
    """Keep different text versions and collapse only byte-identical copies per ID."""
    names = linked(read_csv(DEST / "ucla_recordings.csv"))
    records = {
        x["identifier"]: (x["show"], x["date"])
        for x in read_csv(DEST / "recordings.csv")
        if x["in_slot"] == "1" and (x["show"], x["date"]) in names
    }
    texts = ucla_text(set(names.values()))
    for identifier, digest, body in versions(records):
        show, day = records[identifier]
        prior = (date.fromisoformat(day) - timedelta(days=7)).isoformat()
        name = names[show, day]
        control = names.get((show, prior))
        yield {
            "show": show,
            "date": day,
            "identifier": identifier,
            "sha256": digest,
            "filename": name,
            "prior_filename": control or "",
            **comparison(texts[name], texts[control] if control else None, body),
        }


def versions(records):
    """Read each version from one indexed source, checking its raw hash."""
    wanted = {}
    for x in read_csv(DEST / "observations.csv"):
        if x["identifier"] in records and x["status"] == "text":
            key = x["identifier"], x["sha256"]
            wanted.setdefault(key, (x["source"], int(x["row_number"])))
    locations = {where: key for key, where in wanted.items()}
    sources = {name for name, _ in locations}
    for path in FILES:
        if path.name not in sources:
            continue
        for number, row in enumerate(observations(path), 1):
            key = locations.pop((path.name, number), None)
            if key is None:
                continue
            if key != (row["identifier"], fingerprint(row)[2]):
                raise ValueError(f"Stale index for {path.name} at {number}")
            yield *key, row["text"]
    if locations:
        raise ValueError(f"Missing {len(locations)} indexed caption versions")


if __name__ == "__main__":
    write_csv("caption_pairs.csv", list(matches()), DEST)
