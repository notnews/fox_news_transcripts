"""Compare the two Fox indexes in Harvard Dataverse Q2KIES version 2."""

import csv
import gzip
import hashlib
import sys
import tarfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from urllib.parse import urlsplit

FILES = {
    "earlier": ("foxnews-transcript.csv.gz", "foxnews-transcript-text.tar.gz"),
    "refresh": (
        "foxnews-transcript-urls-2025.csv.gz",
        "fnc_transcripts_text_2025.tar.gz",
    ),
}


def read_release(root: Path, release: str) -> dict:
    """Keep one observation per URL, including failed and ambiguous joins."""
    index, archive = FILES[release]
    texts = {}
    with (
        gzip.open(root / archive) as source,
        tarfile.open(fileobj=source, mode="r|", bufsize=262144) as tar,
    ):
        for member in tar:
            if not member.isfile() or not member.name.endswith(".txt"):
                continue
            key = Path(member.name).stem
            if key in texts:
                raise ValueError(f"Repeated text filename: {key}")
            raw = tar.extractfile(member).read()
            texts[key] = (len(raw.decode().split()), hashlib.sha256(raw).hexdigest())
    rows = {}
    with gzip.open(root / index, "rt", encoding="utf8", newline="") as source:
        for row in csv.DictReader(source):
            url = row["url"]
            if not url or url in rows:
                raise ValueError(f"Empty or repeated URL: {url}")
            key = Path(row["html_file"]).stem
            n, digest = texts.get(key, (None, ""))
            kind = urlsplit(url).path.split("/")[1]
            rows[url] = {
                "year": row["publicationDate"][:4],
                "path": kind,
                "key": key,
                "words": n,
                "sha256": digest,
                "category": row["category"],
            }
    counts = Counter(r["key"] for r in rows.values())
    if texts.keys() - counts.keys():
        raise ValueError("Unindexed text files")
    for row in rows.values():
        row["shared_key"] = counts[row["key"]] > 1
    return rows


def main(root: Path, out: Path) -> None:
    """Write a private comparison ledger and a public-safe annual summary."""
    out.mkdir(exist_ok=True, parents=True)
    releases = {name: read_release(root, name) for name in FILES}
    with (
        (out / "ledger.csv").open("w", newline="") as ledger,
        (out / "annual.csv").open("w", newline="") as annual,
    ):
        detail = csv.writer(ledger)
        summary = csv.writer(annual)
        detail.writerow(
            [
                "release",
                "url",
                "year",
                "path",
                "key",
                "words",
                "sha256",
                "category",
                "shared_key",
                "other_release",
            ]
        )
        summary.writerow(
            [
                "release",
                "year",
                "urls",
                "missing",
                "empty",
                "positive",
                "transcript_positive",
                "long",
                "mean_positive",
                "mean_transcript",
            ]
        )
        for name, rows in releases.items():
            other = releases["earlier" if name == "refresh" else "refresh"]
            years = defaultdict(list)
            for url, row in rows.items():
                years[row["year"]].append(row)
                match = other.get(url)
                if match is None:
                    status = "absent"
                elif row["sha256"] and row["sha256"] == match["sha256"]:
                    status = "same"
                else:
                    status = "different_or_missing"
                detail.writerow([name, url, *row.values(), status])
            for year, group in sorted(years.items()):
                n = [r["words"] for r in group]
                positive = [w for w in n if w]
                transcripts = [
                    r["words"]
                    for r in group
                    if r["words"] and r["path"] == "transcript"
                ]
                summary.writerow(
                    [
                        name,
                        year,
                        len(n),
                        n.count(None),
                        n.count(0),
                        len(positive),
                        len(transcripts),
                        sum(w >= 5000 for w in positive),
                        round(mean(positive), 2) if positive else "",
                        round(mean(transcripts), 2) if transcripts else "",
                    ]
                )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
