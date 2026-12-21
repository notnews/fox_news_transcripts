"""Extract Fox source paragraphs offline, retaining the unmodified notice."""

import json
from datetime import datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from bs4 import BeautifulSoup, SoupStrainer

from pipeline.recovery.fetch_recovery import checkpoint, frame, read
from pipeline.recovery.recovery import OUT

SCHEMA = pa.schema(
    [
        ("url", pa.string()),
        ("status", pa.int32()),
        ("error", pa.string()),
        ("final", pa.string()),
        ("fetched_at", pa.string()),
        ("sha256", pa.string()),
        ("canonical", pa.string()),
        ("published", pa.date32()),
        ("title", pa.string()),
        ("raw", pa.string()),
    ]
)


def parse(html):
    """Keep site-local publication date and distinguish it from broadcast date."""
    soup = BeautifulSoup(
        html, "html.parser", parse_only=SoupStrainer(["time", "h1", "link", "div"])
    )
    canonical = soup.select_one('link[rel="canonical"]')
    title = soup.find("h1")
    stamp = soup.select_one("time[datetime]")
    published = datetime.fromisoformat(stamp["datetime"]).date() if stamp else None
    paragraphs = [
        " ".join(p.get_text(" ", strip=True).split())
        for p in soup.select(".article-body p")
        if not p.find_parent(class_="caption")
    ]
    return {
        "canonical": canonical.get("href") if canonical else None,
        "title": title.get_text(" ", strip=True) if title else None,
        "published": published,
        "raw": "\n".join(filter(None, paragraphs)),
    }


def main(out=OUT, paths=None):
    """Reuse extracted rows only if the source hash and parser match."""
    from pipeline.coverage.selection import file_hash

    folder = out / "extracted"
    folder.mkdir(exist_ok=True)
    parser = file_hash(Path(__file__))
    rows = []
    for path in frame() if paths is None else paths:
        if not checkpoint(path).exists():
            continue
        row = read(path)
        row["url"] = row.pop("path")
        html = row.pop("html")
        if row["status"] == 200:
            cache = folder / (parser[:12] + "-" + row["sha256"] + ".json")
            if not cache.exists():
                info = parse(html)
                tmp = cache.with_suffix(".part")
                tmp.write_text(json.dumps(info, default=str))
                tmp.replace(cache)
            info = json.loads(cache.read_text())
            if info["published"]:
                info["published"] = datetime.fromisoformat(info["published"]).date()
            row.update(info)
        rows.append(row)
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), out / "sources.parquet")


if __name__ == "__main__":
    main()
