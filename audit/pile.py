"""Build a conservative dialogue corpus and a separate collection of other pages."""

import ast
import hashlib
import re
import sqlite3
import zlib
from datetime import UTC, datetime
from itertools import islice
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from bs4 import BeautifulSoup

ROOT = Path("data/pile")
NOTICE = re.compile(
    r"^(?:[A-Z][a-z]{2,4}\. \d+, \d{4} \S )?"
    r"(?:this is|the following is) (?:a |an |the )?"
    r"(?:(rush|partial|full|complete) )?transcript\b",
    re.IGNORECASE,
)
DATE = re.compile(r"\b([A-Z][a-z]+ \d{1,2}, \d{4})\b")
FOOT = re.compile(
    r"(?im)<?(?:copy: *)?content and\s+programming copyright"
    r"|^(?:transcription )?copyright \d{4} voxant"
    r"|^this article was written by fox news staff\."
)
# Formatting on Fox pages alternates between all caps, title case and split labels.
TURN = re.compile(
    r'(?m)^(?:"FOX NEWS SUNDAY" HOST CHRIS WALLACE|'
    r"[A-Z][A-Z .,()&\u2019'\u201c\u201d\"/-]{1,75}"
    r"|[A-Z][a-z\u2019'-]+(?: [A-Z][A-Za-z\u2019'.-]+){1,4}(?:, [A-Za-z .'-]+)?)"
    r"(?: \((?:on camera|voice-over|voice over)\))?[ ]*:"
)
BAD = re.compile(
    r"(?i)^(?:watch |read |click |video:|copyright|disclaimer|update:"
    r"|copy:|source:|note:|advertisement)"
)
MONO = (
    "gregs-monologue",
    "talking-points",
    "off-the-record",
    "common-sense",
    "hannitys-monologue",
)


def digest(text):
    """Identify identical text across URLs, ignoring layout."""
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()


def clean(raw, path, tag):
    """Return the dialogue and preserve every removed boundary separately."""
    if raw.lstrip().lower().startswith(("<!doctype", "<html")):
        raw = BeautifulSoup(raw, "html.parser").get_text("\n", strip=True)
    text = re.sub(r"[ \t\xa0]+", " ", raw).strip()
    text = re.sub(r"\n+: ", ": ", text)
    notice = NOTICE.match(" ".join(text[:300].split()))
    fallback = "review" if path == "transcript" else "other"
    if any(t in tag for t in MONO):
        fallback = "commentary"
    foot = FOOT.search(text, max(0, len(text) - 1800))
    body = text[: foot.start()].strip() if foot else text
    matches = (m for m in TURN.finditer(body) if not BAD.match(m[0]))
    turns = list(islice(matches, 2))
    # Some Cavuto interviews have no notice. Require corroboration from
    # the tag, opening host credit, transcription footer and repeated turns.
    interview = (
        tag == "/category/shows/your-world-cavuto/interviews"
        and path == "transcript"
        and not notice
        and foot is not None
        and re.match(r"^NEIL CAVUTO, HOST OF", body)
        and len(re.findall(r"(?m)^CAVUTO:", body)) >= 2
        and any(not t[0].startswith(("NEIL CAVUTO", "CAVUTO")) for t in turns)
    )
    if not (notice or interview) or len(turns) < 2 or turns[0].start() > 650:
        return (fallback, raw, "", "", None, None)
    first = turns[0].start()
    # The opening can contain spoken words before the first labeled speaker.
    end = re.search(r"(?i)may be updated\s*\.", body[:first])
    if end and notice:
        first = end.end()
        ad = re.match(
            r'(?is)\s*watch\s+[^!]{1,180}?(?:\bET[.!]|Factor!["\u201d]?)',
            body[first : turns[0].start()],
        )
        if ad:
            first += ad.end()
    prefix = body[:first].strip()
    speech = body[first:].strip()
    if len(speech.split()) < 40:
        return ("review", raw, "", "", None, None)
    found = DATE.search(" ".join(prefix.split()))
    day = None
    if found:
        try:
            day = datetime.strptime(found[1], "%B %d, %Y").replace(tzinfo=UTC).date()
        except ValueError:
            day = None
    return (
        "dialogue",
        speech,
        prefix,
        text[len(body) :].strip(),
        day,
        (notice[1] or "unspecified").lower() if notice else None,
    )


def prepare(db):
    """Resolve each URL once and preserve every input in the decision ledger."""
    db.executescript("""
    DROP TABLE IF EXISTS choices;
    CREATE TABLE choices AS
    WITH keys AS (
      SELECT *,count(*) OVER(PARTITION BY release,key) AS uses FROM pages
    ), candidates AS (
      SELECT release,url,key,published,title,category,uses,sha,
        CASE WHEN sha IS NULL THEN 'missing'
             WHEN sha =
               'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'
             THEN 'empty' WHEN uses>1 THEN 'shared_key' ELSE 'usable' END AS status
      FROM keys LEFT JOIN files USING(release,key)
    )
    SELECT *,row_number() OVER(PARTITION BY url ORDER BY
          status='usable' DESC,release DESC) AS priority FROM candidates;
    """)
    db.commit()


def records(db):
    """Read candidate pages with release metadata and classify the text itself."""
    for release, url, _key, pub, title, cat, sha, blob in db.execute("""
      SELECT c.release,url,c.key,published,title,category,c.sha,body FROM choices c
      JOIN files f USING(release,key) WHERE priority=1 AND status='usable'
      """):
        tag = (ast.literal_eval(cat) if cat else {}).get("url") or ""
        path = url.split("/")[1]
        raw = zlib.decompress(blob).decode()
        kind, text, head, tail, day, notice = clean(raw, path, tag)
        evidence = None
        if kind == "dialogue":
            evidence = "fox_notice" if notice else "cavuto_interview"
        yield {
            "url": url,
            "release": release,
            "published": pub,
            "title": title,
            "tag": tag,
            "source_sha256": sha,
            "kind": kind,
            "evidence": evidence,
            "text": text,
            "prefix": head,
            "suffix": tail,
            "air_date": day,
            "notice": notice,
            "words": len(text.split()),
            "text_id": digest(text),
        }


def main():
    """Write bounded Parquet batches so the corpus need not fit in memory."""
    tmp = ROOT / "candidates.part"
    with sqlite3.connect(ROOT / "pages.sqlite") as db:
        prepare(db)
        types = {"air_date": pa.date32(), "words": pa.int32()}
        schema = pa.schema([(k, types.get(k, pa.string())) for k in next(records(db))])
        with pq.ParquetWriter(tmp, schema, compression="zstd") as writer:
            batch = []
            for row in records(db):
                batch.append(row)
                if len(batch) == 500:
                    writer.write_table(pa.Table.from_pylist(batch, schema=schema))
                    batch = []
            if batch:
                writer.write_table(pa.Table.from_pylist(batch, schema=schema))
    db.close()
    tmp.replace(ROOT / "candidates.parquet")


if __name__ == "__main__":
    main()
