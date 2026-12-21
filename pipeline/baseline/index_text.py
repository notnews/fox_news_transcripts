"""Index V2 without extracting arbitrary archive paths or expanding tarballs on disk."""

import csv
import gzip
import hashlib
import sqlite3
import tarfile
import zlib
from pathlib import Path

INPUT = Path("data/v2")
CACHE = Path("data/pile/pages.sqlite")
SOURCES = {
    "earlier": ("foxnews-transcript.csv.gz", "foxnews-transcript-text.tar.gz"),
    "refresh": (
        "foxnews-transcript-urls-2025.csv.gz",
        "fnc_transcripts_text_2025.tar.gz",
    ),
}


def build() -> None:
    """Reject repeated keys and publish the local cache only after both scans finish."""
    CACHE.parent.mkdir(exist_ok=True, parents=True)
    tmp = CACHE.with_suffix(".part")
    with sqlite3.connect(tmp) as db:
        db.executescript("""
        DROP TABLE IF EXISTS files;
        DROP TABLE IF EXISTS pages;
        CREATE TABLE files(release,key,sha,body,PRIMARY KEY(release,key));
        CREATE TABLE pages(release,url,key,published,title,category,
                     PRIMARY KEY(release,url));
        """)
        for release, (index, archive) in SOURCES.items():
            with gzip.open(INPUT / index, "rt", encoding="utf8", newline="") as source:
                for row in csv.DictReader(source):
                    db.execute(
                        "INSERT INTO pages VALUES(?,?,?,?,?,?)",
                        (
                            release,
                            row["url"],
                            Path(row["html_file"]).stem,
                            row["publicationDate"],
                            row["title"],
                            row["category"],
                        ),
                    )
            with (
                gzip.open(INPUT / archive) as source,
                tarfile.open(fileobj=source, mode="r|", bufsize=262144) as tar,
            ):
                for member in tar:
                    if not member.isfile() or not member.name.endswith(".txt"):
                        continue
                    raw = tar.extractfile(member).read()
                    db.execute(
                        "INSERT INTO files VALUES(?,?,?,?)",
                        (
                            release,
                            Path(member.name).stem,
                            hashlib.sha256(raw).hexdigest(),
                            zlib.compress(raw, 1),
                        ),
                    )
            db.commit()
        db.execute("CREATE INDEX by_url ON pages(url)")
    db.close()
    tmp.replace(CACHE)


if __name__ == "__main__":
    build()
