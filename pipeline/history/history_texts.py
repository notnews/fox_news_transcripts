"""Build a local analysis pile with auditable date evidence and exclusions."""

from collections import Counter, defaultdict

import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.baseline.pile import digest
from pipeline.coverage.report_days import DIR, OUT, SCAN
from pipeline.history.history import aggregate, changes
from pipeline.recovery.recovery_results import read_csv, write_csv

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


def other_pages():
    """Preserve unclassified openings and raw commentary outside dialogue."""
    pages = {r["url"]: r for r in pq.read_table(SCAN / "sources.parquet").to_pylist()}
    evidence = []
    commentary = []
    for r in read_csv(SCAN / "decisions.csv"):
        if r["decision"] != "no_program":
            continue
        row = pages[r["url"]]
        opening = (row["raw"] or "").partition("\n")[0]
        grape = "grapevine" in opening.lower()
        if grape:
            commentary.append(row)
        evidence.append(
            {
                "url": r["url"],
                "published": r["published"],
                "grapevine": int(grape),
                "opening": opening[:140],
            }
        )
    write_csv("unassigned.csv", evidence, SCAN)
    pq.write_table(pa.Table.from_pylist(commentary), SCAN / "grapevine_pages.parquet")


def revised():
    """Report every dated text, including dates outside the calendar."""
    data = pq.read_table(
        SCAN / "dated_dialogue.parquet",
        columns=["show", "air_date", "words", "date_basis"],
    ).to_pylist()
    words = Counter()
    counts = Counter()
    totals = defaultdict(Counter)
    for r in data:
        day = str(r["air_date"])
        for period in [day[:4], day[:7]]:
            for show in [r["show"], "all"]:
                g = totals[show, period]
                g["n_transcripts"] += 1
                g["delayed_caption"] += int(r["date_basis"] == "delayed_caption")
                g["words"] += r["words"]
        counts[r["show"], day] += 1
        words[r["show"], day] += r["words"]
    regular = defaultdict(list)
    panel = defaultdict(list)
    for r in read_csv(SCAN / "calendar_join.csv"):
        if r["status"] != "regular":
            continue
        key = r["show"], r["date"]
        r.update(web_pages=counts[key], web_words=words[key])
        panel[r["show"], int(r["date"][:4])].append(r)
        for period in [r["date"][:4], r["date"][:7]]:
            for show in [r["show"], "all"]:
                regular[show, period].append(r)
    output = []
    for key in sorted(set(regular) | set(totals)):
        show, period = key
        g = totals[key]
        a = aggregate(regular[key])
        mean = round(g["words"] / g["n_transcripts"], 1) if g["n_transcripts"] else None
        output.append(
            {
                "show": show,
                "period": period,
                "n_transcripts": g["n_transcripts"],
                "delayed_caption": g["delayed_caption"],
                "words": g["words"],
                "mean_words": mean,
                "regular_pages": a.get("pages", 0),
                "regular_dates": a.get("dates", 0),
                "represented": a.get("represented", 0),
                "recorded_in_slot": a.get("recorded_in_slot", 0),
                "web_and_slot": a.get("web_and_slot", 0),
                "slot_pct": a["slot_pct"],
            }
        )
    for unit, size in [("year", 4), ("month", 7)]:
        write_csv(
            f"dated_{unit}.csv", [r for r in output if len(r["period"]) == size], SCAN
        )
    write_csv(
        "dated_changes.csv",
        sorted(changes(panel), key=lambda r: -abs(r["change_pp"])),
        SCAN,
    )


def main():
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
    days = Counter()
    dest = SCAN / "dated_dialogue.parquet"
    tmp = dest.with_suffix(".part")
    with pq.ParquetWriter(tmp, SCHEMA, compression="zstd") as writer:
        for f in [
            OUT / "analysis.parquet",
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
                    days[str(day), show, basis] += 1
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
    summary = []
    for r in read_csv(SCAN / "calendar_join.csv"):
        key = r["date"], r["show"]
        if days[(*key, "within_30_days")] != int(r["web_pages"]):
            raise ValueError(key)
        extra = days[(*key, "delayed_caption")]
        summary.append(
            {
                "date": key[0],
                "show": key[1],
                "status": r["status"],
                "recorded_in_slot": r["recorded_in_slot"],
                "within_30_days": r["web_pages"],
                "delayed_caption": extra,
                "total": int(r["web_pages"]) + extra,
            }
        )
    write_csv("date_sensitivity.csv", summary, SCAN)


if __name__ == "__main__":
    main()
    other_pages()
    revised()
