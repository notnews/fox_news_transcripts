"""Independent diagnostics for the published V3 files. Write local review lists."""

import csv
import hashlib
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path("data/pile")
OUT = Path("data/audit")


def grams(text):
    """Five-word phrases ignore punctuation, case and line breaks."""
    tokens = re.findall("[a-z0-9]+", text.lower())
    return set(zip(*(tokens[i:] for i in range(5)), strict=False))


def main():
    """Count diagnostic flags without changing any inclusion decisions."""
    OUT.mkdir(exist_ok=True, parents=True)
    seen = {}
    urls = set()
    labels = re.compile(r"^([A-Z][A-Z '.-]{2,30}):", re.MULTILINE)
    flags = Counter()
    fill = defaultdict(Counter)
    totals = defaultdict(Counter)
    caps = {
        r["date"]: grams(r["text"])
        for r in pq.read_table(ROOT / "captions.parquet").to_pylist()
        if r["words"]
    }
    with (OUT / "flags.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(["flag", "url", "value"])

        def flag(key, url, value):
            flags[key] += 1
            writer.writerow([key, url, value])

        for table in ("transcripts", "additional"):
            for batch in pq.ParquetFile(ROOT / f"{table}.parquet").iter_batches(256):
                for r in batch.to_pylist():
                    url, text = r["url"], r["text"]
                    if url in urls or len(text.split()) != r["words"]:
                        raise ValueError(url)
                    urls.add(url)
                    pub = date.fromisoformat(r["published"][:10])
                    counts = fill[table, r["release"], pub.year]
                    counts["rows"] += 1
                    counts.update(k for k, v in r.items() if v is not None and v != "")
                    turns = Counter(labels.findall(text))
                    if table == "additional":
                        if (
                            r["decision"] in ("other", "review", "commentary")
                            and sum(n >= 3 for n in turns.values()) >= 2
                        ):
                            if r["decision"] == "review":
                                start = text[:180].lower()
                                if "transcript" in start:
                                    flag("review_transcript", url, r["words"])
                                elif "cost of freedom recap" in start:
                                    flag("review_recap", url, r["words"])
                            flag("exchange_" + r["decision"], url, turns.most_common(2))
                        continue
                    day = r["air_date"]
                    totals[pub.year].update(
                        pages=1,
                        words=r["words"],
                        dated=int(day is not None),
                        explicitly_partial=int(r["notice"] == "partial"),
                        long_pages=int(r["words"] >= 5000),
                        earlier=int(r["release"] == "earlier"),
                    )
                    digest = hashlib.sha256(
                        re.sub("[^a-z0-9]", "", text.lower()).encode()
                    ).digest()
                    if digest in seen:
                        flag("normalized_copy", url, seen[digest])
                    seen[digest] = url
                    if day and not -1 <= (pub - day).days <= 30:
                        flag("date_gap", url, (pub - day).days)
                    if not turns:
                        flag("no_simple_label", url, r["words"])
                    if (
                        day in caps
                        and r["words"] >= 5000
                        and "the five" in r["prefix"].lower()
                    ):
                        phrases = grams(text)
                        hits = {d: len(phrases & c) for d, c in caps.items()}
                        flag(
                            "caption",
                            url,
                            (
                                day.isoformat(),
                                hits[day],
                                max(n for d, n in hits.items() if d != day),
                            ),
                        )
    with (ROOT / "coverage.csv").open() as file:
        for row in csv.DictReader(file):
            year = int(row.pop("publication_year"))
            if totals.pop(year) != {k: int(v) for k, v in row.items()}:
                raise ValueError(year)
    if totals or len(urls) != 46722:
        raise ValueError("Unexpected population")
    with (OUT / "filled.csv").open("w") as file:
        writer = csv.writer(file)
        cols = sorted(set().union(*fill.values()))
        writer.writerow(["table", "source_vintage", "year", *cols])
        for key, c in sorted(fill.items()):
            writer.writerow([*key, *(c[k] for k in cols)])
    slots = Counter()
    missing = []
    for r in pq.read_table(ROOT / "recordings.parquet").to_pylist():
        day = r["date_eastern"]
        if (
            r["show"] == "The Five"
            and day.weekday() < 5
            and r["time_eastern"] == "17:00:00"
        ):
            if not r["candidate_urls"]:
                missing.append((day, r["identifier"]))
            slots[day.year, bool(r["candidate_urls"])] += 1
    with (OUT / "five_unlinked.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(["date", "identifier"])
        writer.writerows(sorted(missing))
    with (OUT / "five_coverage.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(["year", "linked", "recordings"])
        for year in sorted({y for y, _ in slots}):
            writer.writerow(
                [year, slots[year, True], slots[year, True] + slots[year, False]]
            )
    with (OUT / "flag_counts.csv").open("w") as file:
        csv.writer(file).writerows(sorted(flags.items()))


if __name__ == "__main__":
    main()
