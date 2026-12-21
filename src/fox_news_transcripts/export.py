"""Build the 2003-2022 release from reviewed texts and recording evidence."""

import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pyarrow as pa
import pyarrow.parquet as pq

from fox_news_transcripts import captions, summarize, validate
from fox_news_transcripts.classify import classify
from fox_news_transcripts.clean import digest
from fox_news_transcripts.coverage import (
    build_calendar,
    calendar,
    period_index,
    regular,
)
from fox_news_transcripts.extent import notice, scope
from fox_news_transcripts.recordings import recordings
from fox_news_transcripts.sources import (
    BROADCAST,
    DEST,
    DIR,
    OUT,
    RECOVERY,
    ROOT,
    SCAN,
    file_hash,
    read_csv,
    write_csv,
)

START, END = "2003-01-01", "2022-12-31"
SCHEMA = pa.schema(
    [
        ("url", pa.string()),
        ("text_id", pa.string()),
        ("show", pa.string()),
        ("air_date", pa.date32()),
        ("published", pa.date32()),
        ("publication_lag_days", pa.int32()),
        ("date_basis", pa.string()),
        ("input", pa.string()),
        ("words", pa.int32()),
        ("text", pa.string()),
    ]
)


def dated_texts():
    """Keep date exceptions identifiable and the historical calendar unchanged."""
    links = {r["url"]: r for r in read_csv(SCAN / "page_links.csv")}
    confirmed = {
        r["url"]
        for r in read_csv(SCAN / "date_evidence.csv")
        if r["result"] == "caption_supported"
    }
    expected = {
        u for u, r in links.items() if r["eligibility"] == "eligible"
    } | confirmed
    seen = set()
    ids = set()

    dest = DEST / "dated_dialogue.parquet"
    tmp = dest.with_suffix(".part")
    with pq.ParquetWriter(tmp, SCHEMA, compression="zstd") as writer:
        for f in [
            BROADCAST / "analysis.parquet",
            DIR / "reviewed_supplement.parquet",
            SCAN / "supplement.parquet",
            SCAN / "caption_supported.parquet",
        ]:
            for batch in pq.ParquetFile(f).iter_batches(256):
                rows = []
                for r in batch.to_pylist():
                    u = r["url"]
                    if u not in expected:
                        continue
                    day = r["air_date"]
                    published = r.get("published_date") or r.get("published")
                    lag = (published - day).days
                    show = r.get("reviewed_show") or r["notice_show"]
                    if (
                        not show
                        or u in seen
                        or r["text_id"] in ids
                        or digest(r["text"]) != r["text_id"]
                        or len(r["text"].split()) != r["words"]
                    ):
                        raise ValueError(u)
                    if u in confirmed:
                        if f.name != "caption_supported.parquet" or lag <= 30:
                            raise ValueError(u)
                        basis = "delayed_caption"
                    else:
                        if (
                            not 0 <= lag <= 30
                            or links[u]["show"] != show
                            or links[u]["date"] != str(day)
                        ):
                            raise ValueError(u)
                        basis = "within_30_days"
                    seen.add(u)
                    ids.add(r["text_id"])

                    rows.append(
                        {
                            **r,
                            "show": show,
                            "published": published,
                            "publication_lag_days": lag,
                            "date_basis": basis,
                            "input": f.name,
                        }
                    )
                writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
    if expected != seen or pq.ParquetFile(tmp).metadata.num_rows != len(expected):
        raise ValueError("Missing or unexpected text")
    tmp.replace(dest)


def openings():
    """Use the retained source for each URL, including replayed pages."""
    source = {
        r["url"]: r["source"]
        for r in pq.read_table(
            BROADCAST / "analysis.parquet", columns=["url", "source"]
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


def pages(schedule, index):
    """Match program and date without assigning a specific airing."""
    source, evidence = openings()
    f = DEST / "dated_dialogue.parquet"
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
                "schedule_status": regular(r["show"], day, index)[0],
                "recorded_in_slot": item.get("recorded_in_slot", ""),
                "catalog": item.get("catalog", "0"),
            }


def prepare():
    """Keep the source-only table free of transcript outcomes."""
    DEST.mkdir(parents=True, exist_ok=True)
    dated_texts()

    def save(name, rows):
        write_csv(name + ".csv", rows, DEST)

    periods = read_csv(Path("data/program_periods.csv"))
    index = period_index(periods)
    segments = {
        (r["show"], r["date"]): int(r["vanderbilt_segments"])
        for r in read_csv(SCAN / "left.csv")
        if int(r["vanderbilt_segments"])
    }
    records = recordings()
    cal = [r for r in calendar(records, segments, index) if START <= r["date"] <= END]
    keys = {(r["show"], r["date"]): r for r in cal}
    if len(keys) != len(cal):
        raise ValueError("Duplicate opportunity")
    save("calendar", cal)
    save(
        "periods",
        [{**r, "end": min(END, r["end"])} for r in periods if r["start"] <= END],
    )
    save(
        "recordings",
        [r for r in records if START <= r["date"] <= END],
    )
    docs = list(pages(keys, index))
    if len(docs) != len({r["text_id"] for r in docs}) or len(docs) != len(
        {r["url"] for r in docs}
    ):
        raise ValueError("Repeated text or URL")
    save("pages", docs)


def build_pages():
    """Join by normalized text ID and preserve every page, including off-days."""
    pages = {r["text_id"]: r for r in read_csv(DEST / "pages.csv")}
    matches = {r["text_id"]: r for r in read_csv(DEST / "caption_pages.csv")}
    target = OUT / "dialogue.parquet"
    tmp = target.with_suffix(".part")
    source = pq.ParquetFile(DEST / "dated_dialogue.parquet")
    result = []
    with pq.ParquetWriter(tmp, source.schema_arrow, compression="zstd") as writer:
        for batch in source.iter_batches(128):
            retained = []
            for r in batch.to_pylist():
                tid = r["text_id"]
                if tid not in pages:
                    continue
                p = pages.pop(tid)
                if p["url"] != r["url"] or int(p["words"]) != len(r["text"].split()):
                    raise ValueError(tid)
                p.pop("catalog")
                p.update(scope(p, r["text"], matches.pop(tid, {})))
                retained.append(r)
                result.append(p)
            if retained:
                writer.write_table(
                    pa.Table.from_pylist(retained, schema=source.schema_arrow)
                )
    if pages or matches:
        raise ValueError("Unmatched page or caption ID")
    tmp.replace(target)
    write_csv("pages.csv", result, OUT)
    return result


def bundle(path, files):
    """Write stable member timestamps and verify before replacing the destination."""
    temp = path.with_suffix(".part")
    with ZipFile(temp, "w") as archive:
        for name, source in sorted(files.items()):
            archive.writestr(
                ZipInfo(name), source.read_bytes(), compress_type=ZIP_DEFLATED
            )
    with ZipFile(temp) as archive:
        if archive.testzip() or set(archive.namelist()) != set(files):
            raise ValueError(path)
    temp.replace(path)


def package():
    """Produce two archives and a checksum for each deliverable."""
    files = {
        name + ".csv": OUT / (name + ".csv")
        for name in (
            "pages",
            "calendar",
            "coverage",
            "periods",
            "recordings",
            "exceptions",
            "fox_report_check",
            "caption_pages",
            "caption_dates",
            "year",
            "month",
            "show_year",
            "show_month",
        )
    }
    code = Path(__file__).parent
    files["README.md"] = Path("data/README.md")
    for name in ("summarize.py", "validate.py"):
        files[name] = code / name
    bundle(OUT / "metadata.zip", files)
    scripts = {"README.md": Path("data/scripts.md"), "LICENSE": Path("LICENSE")}
    for name in (
        "__init__",
        "coverage",
        "extent",
        "deduplicate",
        "rebuild",
        "summarize",
        "validate",
    ):
        scripts[f"fox_news_transcripts/{name}.py"] = code / f"{name}.py"
    bundle(OUT / "scripts.zip", scripts)
    with (OUT / "SHA256SUMS.txt").open("w") as f:
        for name in ("dialogue.parquet", "metadata.zip", "scripts.zip"):
            f.write(f"{file_hash(OUT / name)}  {name}\n")


def main():
    """Rebuild the reviewed collection, validate it, then package the release."""
    prepare()
    captions.main()
    OUT.mkdir(exist_ok=True, parents=True)
    tables = build_calendar(
        read_csv(DEST / "calendar.csv"),
        build_pages(),
        read_csv(DEST / "caption_dates.csv"),
    )
    for name, rows in tables.items():
        write_csv(name + ".csv", rows, OUT)
    for name in ("periods", "recordings", "caption_pages", "caption_dates"):
        write_csv(name + ".csv", read_csv(DEST / (name + ".csv")), OUT)

    summarize.main(OUT)
    validate.main(OUT)
    package()


if __name__ == "__main__":
    main()
