# /// script
# requires-python = ">=3.12"
# dependencies = ["duckdb==2.0.1"]
# ///
"""Partition the URL collection and produce a manifest for every source row."""

import csv
import re
import sqlite3
from pathlib import Path

import duckdb

ROOT = Path("data/pile")


def phrases(text):
    """Compare contiguous speech even when punctuation or layout changed."""
    words = re.findall("[a-z0-9]+", text.lower())
    return set(zip(*(words[i:] for i in range(8)), strict=False))


def overlaps(db):
    """Compare each dated page to retained pages on its day, longest first."""
    db.execute("""
    SELECT url,air_date,text_id,text FROM candidates WHERE kind='dialogue'
    ORDER BY air_date,words DESC,url
    """)
    seen = {}
    retained = {}
    day = None
    while group := db.fetchmany(100):
        for url, date, digest, text in group:
            if day != date:
                retained = {}
                day = date
            if digest in seen:
                yield url, seen[digest], 1.0, "identical"
                continue
            grams = phrases(text) if date else set()
            score, parent = max(
                (
                    (len(grams & other) / len(grams), k)
                    for k, other in retained.items()
                    if grams
                ),
                default=(0, None),
            )
            if score >= 0.8:
                seen[digest] = parent
                yield url, parent, score, "overlap"
            else:
                seen[digest] = url
                if date:
                    retained[url] = grams


def export():
    """Preserve non-dialogue and duplicated material in companion tables."""
    with (
        sqlite3.connect(ROOT / "pages.sqlite") as source,
        (ROOT / "sources.csv").open("w", newline="") as f,
    ):
        rows = source.execute("SELECT * FROM choices ORDER BY url,release")
        writer = csv.writer(f)
        writer.writerow([c[0] for c in rows.description])
        writer.writerows(rows)
    with duckdb.connect() as db:
        db.execute("SET memory_limit='1500MB'; SET threads=2")
        db.execute("SET temp_directory='data/pile/sort'")
        db.execute("""
        CREATE VIEW candidates AS SELECT * REPLACE (
          CASE WHEN kind='dialogue' AND (
            contains(lower(text),'legal transcript for purposes')
            OR contains(lower(text),'programming copyright')
            OR (length(suffix)>900 AND NOT contains(suffix,'Story tips and ideas'))
          ) THEN 'boundary_review' ELSE kind END AS kind
        ) FROM 'data/pile/candidates.parquet';
        CREATE TABLE matches(url VARCHAR,parent VARCHAR,fraction DOUBLE,reason VARCHAR)
        """)
        matches = list(overlaps(db))
        if matches:
            db.executemany("INSERT INTO matches VALUES (?,?,?,?)", matches)
        db.execute("""
        CREATE VIEW classified AS SELECT c.*,m.parent,m.fraction,
          coalesce(m.reason,c.kind) AS decision,
          regexp_extract(tag,'/category/shows/([^/]+)',1) AS show_tag,
          words>=5000 AS long_page,
          CAST(left(published,10) AS DATE)-air_date AS publication_lag_days
        FROM candidates c LEFT JOIN matches m USING(url);
        COPY (SELECT * FROM classified WHERE decision='dialogue'
              ORDER BY air_date,url)
          TO 'data/pile/transcripts.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);
        COPY (SELECT * FROM classified WHERE decision='recap' ORDER BY published,url)
          TO 'data/pile/recaps.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);
        COPY (SELECT * FROM classified WHERE decision NOT IN ('dialogue','recap')
              ORDER BY decision,url)
          TO 'data/pile/additional.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);
        COPY (SELECT s.*,CASE WHEN status!='usable' THEN status
              WHEN priority!='1' THEN 'other_vintage' ELSE c.decision END AS outcome,
              c.text_id,c.parent,c.fraction
              FROM read_csv('data/pile/sources.csv',all_varchar=true) s
              LEFT JOIN classified c USING(url,release) ORDER BY url,release)
          TO 'data/pile/manifest.csv.gz' (HEADER, COMPRESSION GZIP);
        COPY (SELECT left(published,4) AS publication_year,
              count(*) AS pages,count(air_date) AS dated,
              countif(notice='partial') AS explicitly_partial,
              countif(long_page) AS long_pages,countif(release='earlier') AS earlier,
              sum(words) AS words FROM classified WHERE decision='dialogue'
              GROUP BY 1 ORDER BY 1) TO 'data/pile/coverage.csv' (HEADER);
        """)
        problems = db.execute("""
        SELECT count(*)-count(DISTINCT text_id),count(*)-count(DISTINCT url),
        countif(words<40 OR evidence IS NULL OR length(text)=0)
        FROM 'data/pile/transcripts.parquet'
        """).fetchone()
        if any(problems):
            raise ValueError(f"Repeated text, URL or invalid dialogue: {problems}")


if __name__ == "__main__":
    export()
