"""Prepare the four input tables for caption matching and release."""

import re
from pathlib import Path

import pyarrow.parquet as pq

from pipeline.baseline.pile import ROOT
from pipeline.coverage.report_days import DIR, OUT, SCAN
from pipeline.coverage.telecasts import PERIODS, regular
from pipeline.recovery.classify_recovery import classify
from pipeline.recovery.recovery_results import read_csv, write_csv
from pipeline.release.classify import notice

DEST = SCAN / "preview_2003_2022"
RECOVERY = Path("data/audit/recovery")
START, END = "2003-01-01", "2022-12-31"


def openings():
    """Use the retained source for each URL, including replayed pages."""
    source = {
        r["url"]: r["source"]
        for r in pq.read_table(
            OUT / "analysis.parquet", columns=["url", "source"]
        ).to_pylist()
    }
    for file, origin in [
        (DIR / "reviewed_supplement.parquet", "kelly_review"),
        (SCAN / "supplement.parquet", "expanded_sitemap"),
        (SCAN / "caption_supported.parquet", "delayed"),
    ]:
        for r in pq.read_table(file, columns=["url"]).to_pylist():
            source[r["url"]] = origin
    evidence = {}
    for file, accepted in [
        (ROOT / "transcripts.parquet", {"v3.1", "caption_restored"}),
        (ROOT / "additional.parquet", {"additional"}),
        (RECOVERY / "classified.parquet", {"sitemap"}),
        (RECOVERY / "ordinary/classified.parquet", {"ordinary_story"}),
        (DIR / "reviewed_supplement.parquet", {"kelly_review"}),
        (SCAN / "classified.parquet", {"expanded_sitemap", "delayed"}),
    ]:
        field = "text" if file.name == "additional.parquet" else "prefix"
        for batch in pq.ParquetFile(file).iter_batches(256, columns=["url", field]):
            for r in batch.to_pylist():
                url = r["url"]
                if source.get(url) in accepted:
                    raw = r[field] or ""
                    evidence[url] = notice(
                        raw.partition("\n")[0] if field == "text" else raw
                    )
    for r in pq.read_table(RECOVERY / "ordinary/replays.parquet").to_pylist():
        if source.get(r["url"]) == "wayback":
            evidence[r["url"]] = notice(classify(r)["prefix"])
    return source, evidence


def pages(schedule):
    """Match program and date without assigning a specific airing."""
    source, evidence = openings()
    f = SCAN / "dated_dialogue.parquet"
    table = pq.read_table(
        f, columns=[k for k in pq.read_schema(f).names if k != "text"]
    )
    for r in table.to_pylist():
        day = str(r["air_date"])
        if START <= day <= END:
            url = r["url"]
            label, opening = evidence[url]
            item = schedule.get((r["show"], day), {})
            yield {
                **r,
                "origin": source[url],
                "notice_label": label,
                "notice_opening": opening,
                "mentions_editing": int(
                    bool(re.search(r"\bedited\b", opening, re.IGNORECASE))
                ),
                "explicit_excerpt": int(label in {"partial", "excerpt"}),
                "schedule_status": regular(r["show"], day)[0],
                "recorded_in_slot": item.get("recorded_in_slot", ""),
                "catalog": item.get("catalog", "0"),
            }


def main():
    """Keep the source-only table free of transcript outcomes."""
    DEST.mkdir(exist_ok=True)

    def save(name, rows):
        write_csv(name + ".csv", rows, DEST)

    cal = [r for r in read_csv(SCAN / "calendar.csv") if START <= r["date"] <= END]
    keys = {(r["show"], r["date"]): r for r in cal}
    if len(keys) != len(cal):
        raise ValueError("Duplicate opportunity")
    save("calendar", cal)
    save(
        "periods",
        [{**r, "end": min(END, r["end"])} for r in PERIODS if r["start"] <= END],
    )
    save(
        "recordings",
        [
            r
            for r in read_csv(SCAN / "recording_links.csv")
            if START <= r["date"] <= END
        ],
    )
    docs = list(pages(keys))
    if len(docs) != len({r["text_id"] for r in docs}) or len(docs) != len(
        {r["url"] for r in docs}
    ):
        raise ValueError("Repeated text or URL")
    save("pages", docs)


if __name__ == "__main__":
    main()
