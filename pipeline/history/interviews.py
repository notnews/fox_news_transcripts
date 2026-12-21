"""Recover dialogue leads without assigning an air date from web metadata."""

import csv
import re
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.baseline.pile import BAD, ROOT, TURN
from pipeline.history.speaker_evidence import CLIP, GENERIC, ROLE, evidence
from pipeline.recovery.classify_recovery import notice_info
from pipeline.recovery.story_frame import STORIES

OUT = Path("data/audit/broadcast")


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


def sources():
    """Stream excluded web pages and later retrievals."""
    for path, column in [
        (ROOT / "additional.parquet", "text"),
        (STORIES.parent / "sources.parquet", "raw"),
        (STORIES / "sources.parquet", "raw"),
        (STORIES / "replays.parquet", "raw"),
    ]:
        for batch in pq.ParquetFile(path).iter_batches(128):
            for row in batch.to_pylist():
                yield path, row, row[column] or ""


def collect():
    """Find leads using changes in speaker labels outside marked clips."""
    OUT.mkdir(exist_ok=True, parents=True)
    decisions = {}
    for folder in (STORIES.parent, STORIES):
        with (folder / "decisions.csv").open() as f:
            decisions.update({r["url"]: r["decision"] for r in csv.DictReader(f)})
    seen = set(
        pq.read_table(STORIES / "analysis.parquet", columns=["url"])
        .column(0)
        .to_pylist()
    )
    rows = []
    for path, row, text in sources():
        url = row["url"]
        reason = row.get("decision") or decisions[url]
        if url in seen or reason not in {"other", "review", "commentary", "no_program"}:
            continue
        if text.count(":") < 6:
            continue
        info = evidence(text)
        if info["outside_changes"] < 5:
            continue
        seen.add(url)
        names = repeated(text)
        opening = " ".join(text.split())[:300]
        show, day = notice_info(opening.split(":", 1)[0])
        rows.append(
            {
                "url": url,
                "source": str(path),
                "prior": reason,
                "published": str(row["published"] or "")[:10],
                "tag": row.get("show_tag", ""),
                "notice_show": show or "",
                "notice_date": str(day or ""),
                "recurring": names,
                "outside_changes": info["outside_changes"],
                "unbalanced": info["unbalanced_markers"],
                "opening": opening,
                "text": text,
            }
        )
    pq.write_table(pa.Table.from_pylist(rows), OUT / "leads.parquet")


def review():
    """Preserve pair evidence even for incomplete matches."""
    leads = pq.read_table(OUT / "leads.parquet").to_pylist()
    hits = {}
    with (OUT / "pairs.csv").open() as f:
        for pair in csv.DictReader(f):
            if pair["kind"] != "weak":
                for a, b in [("url_a", "url_b"), ("url_b", "url_a")]:
                    hits.setdefault(pair[a], []).append(pair["kind"] + " " + pair[b])
    for r in leads:
        r.pop("text")
        r["matches"] = " | ".join(hits.get(r["url"], []))
        r["queue"] = queue(r)
    with (OUT / "interviews.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(leads[0]))
        w.writeheader()
        w.writerows(leads)


def queue(row):
    """Separate overlap, speaker and dating uncertainties."""
    if row["matches"]:
        return "overlap"
    if row["unbalanced"] or "|" not in row["recurring"]:
        return "speaker_review"
    if row["notice_show"] and row["notice_date"]:
        return "notice_review"
    return "undated_review"


if __name__ == "__main__":
    {"collect": collect, "review": review}[sys.argv[1]]()
