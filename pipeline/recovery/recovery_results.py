"""Account for each recovery decision and compare with the frozen V3.1 left table."""

import csv
import json
from collections import Counter, defaultdict

import pyarrow as pa
import pyarrow.parquet as pq

from pipeline.coverage.selection import OUT as SELECTION
from pipeline.coverage.selection import ROOT, file_hash
from pipeline.recovery.fetch_recovery import frame
from pipeline.recovery.recovery import OUT


def read_csv(path):
    """Read a keyed audit export."""
    with path.open() as f:
        return list(csv.DictReader(f))


def write_csv(name, rows, out=OUT):
    """Write a table with a header."""
    with (out / name).open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def resolve(rows, overlaps, old_ids):
    """Prefer a longer direct match only within the same program and date."""
    candidates = {r["url"]: r for r in rows if r["state"] == "candidate"}
    kept = set()
    decisions = {}
    for url, row in sorted(
        candidates.items(), key=lambda item: (-item[1]["words"], item[0])
    ):
        links = overlaps.get(url, [])
        if row["text_id"] in old_ids or any(
            u not in candidates
            or candidates[u]["notice_show"] != row["notice_show"]
            or candidates[u]["air_date"] != row["air_date"]
            for u in links
        ):
            decisions[url] = ("overlap_review", "")
        elif matches := sorted(kept.intersection(links)):
            decisions[url] = ("same_day_copy", matches[0])
        elif links and not all(candidates[u]["words"] <= row["words"] for u in links):
            decisions[url] = ("overlap_review", "")
        else:
            kept.add(url)
            decisions[url] = ("retain", "")
    return decisions


def main(out=OUT, paths=None):
    """Do not count a new URL as a new date when another page already represents it."""
    pages = pq.read_table(out / "classified.parquet")
    if pages["url"].to_pylist() != (frame() if paths is None else paths):
        raise ValueError("Recovery frame is incomplete")
    coverage = read_csv(SELECTION / "coverage.csv")
    day_status = {(r["date"], r["show"]): r["status"] for r in coverage}
    overlaps = defaultdict(list)
    for r in read_csv(out / "pairs.csv"):
        if r["kind"] in {"normalized_copy", "near_copy", "contained"}:
            overlaps[r["url_a"]].append(r["url_b"])
            overlaps[r["url_b"]].append(r["url_a"])
    old_ids = set(
        pq.read_table(ROOT / "transcripts.parquet", columns=["text_id"])[
            "text_id"
        ].to_pylist()
    )
    if paths is not None:
        old_ids.update(
            pq.read_table(OUT / "recovered.parquet", columns=["text_id"])[
                "text_id"
            ].to_pylist()
        )
    results = resolve(pages.to_pylist(), overlaps, old_ids)
    ledger = []
    retained = []
    days = defaultdict(list)
    for r in pages.to_pylist():
        url = r["url"]
        key = str(r["air_date"]), r["notice_show"]
        status = day_status.get(key, "outside_frame")
        decision, parent = results.get(url, (r["state"], ""))
        if decision == "retain":
            retained.append(r)
            days[key].append(url)
        ledger.append(
            {
                "url": url,
                "retrieval": r.get("retrieval", "sitemap"),
                "show": r["notice_show"],
                "air_date": r["air_date"],
                "published": r["published"],
                "words": r["words"],
                "state": r["state"],
                "decision": decision,
                "parent": parent,
                "baseline": status,
                "overlap_urls": "|".join(sorted(overlaps[url])),
                "opening": r["prefix"][:160],
            }
        )
    if len({r["text_id"] for r in retained}) != len(retained):
        raise ValueError("Repeated text after cleanup")
    write_csv("decisions.csv", ledger, out)
    pq.write_table(
        pa.Table.from_pylist(retained, schema=pages.schema).drop(["state", "quality"]),
        out / "recovered.parquet",
    )
    dates = []
    for key, urls in sorted(days.items()):
        dates.append(
            {
                "date": key[0],
                "show": key[1],
                "baseline": day_status.get(key, "outside_frame"),
                "n_transcripts": len(urls),
                "urls": "|".join(sorted(urls)),
            }
        )
    write_csv("show_dates.csv", dates, out)
    files = [
        out / k
        for k in [
            "sources.parquet",
            "classified.parquet",
            "pairs.csv",
            "passages.csv",
            "candidates.csv",
            "decisions.csv",
            "recovered.parquet",
            "show_dates.csv",
        ]
    ]
    files.extend([OUT / "inventory.csv", OUT / "sources.csv"])
    if paths is not None:
        files.extend(
            [out / "frame.csv", out / "replays.parquet", OUT / "recovered.parquet"]
        )
    files.extend([ROOT / "transcripts.parquet", SELECTION / "coverage.csv"])
    report = {
        "decisions": Counter(r["decision"] for r in ledger),
        "days": Counter(r["baseline"] for r in dates),
        "sha256": {str(p): file_hash(p) for p in files},
    }
    (out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
