"""Compare a bounded historical Fox sitemap slice to the V3.1 discovery manifest."""

import csv
import gzip
import hashlib
import re
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlsplit

from bs4 import BeautifulSoup

from pipeline.baseline.pile import clean
from pipeline.coverage.selection import EXAMPLES, FOX, file_hash

OUT = Path("data/audit/recovery")
PAGES = range(204, 270)


def inventory():
    """Count each URL once and retain every source page for provenance."""
    with gzip.open("data/pile/manifest.csv.gz", "rt") as f:
        known = {r["url"] for r in csv.DictReader(f)}
    slugs = {x.rsplit("/", 1)[-1] for x in known}
    sources = defaultdict(set)
    with (OUT / "sources.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["sitemap", "sha256", "entries"])
        for page in PAGES:
            path = OUT / f"{page}.xml"
            urls = re.findall(r"<loc>([^<]+)</loc>", path.read_text())
            if not urls:
                raise ValueError(f"Empty sitemap {page}")
            writer.writerow(
                [
                    f"{FOX}sitemap.xml?type=articles&page={page}",
                    file_hash(path),
                    len(urls),
                ]
            )
            for url in urls:
                if url.startswith((FOX + "story/", FOX + "transcript/")):
                    sources[urlsplit(url).path].add(page)
    controls = {"/story/" + s for s in EXAMPLES.values()}
    with (OUT / "inventory.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["path", "pages", "known_url", "known_slug", "group", "control"]
        )
        for path, pages in sorted(sources.items()):
            slug = path.rsplit("/", 1)[-1]
            group = "other_story"
            if path.startswith("/transcript/"):
                group = "transcript_path"
            elif slug.startswith("transcript-"):
                group = "transcript_title"
            writer.writerow(
                [
                    path,
                    "|".join(map(str, sorted(pages))),
                    path in known,
                    slug in slugs,
                    group,
                    path in controls,
                ]
            )


def pilot():
    """Select by URL hash, independent of whether the body parses successfully."""
    with (OUT / "inventory.csv").open() as f:
        paths = [
            row["path"]
            for row in csv.DictReader(f)
            if row["known_slug"] == "False"
            and row["group"] == "transcript_title"
            and row["control"] == "False"
        ]
    return sorted(paths, key=lambda x: hashlib.sha256(x.encode()).digest())[:30]


def inspect():
    """Preserve the source notice, which the general website parser removes."""
    with (OUT / "pilot.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "sha256", "kind", "notice_date", "words", "opening"])
        for url in pilot():
            path = OUT / (url.split("/")[-1] + ".html")
            if not path.exists():
                writer.writerow([url, "", "missing", "", "", ""])
                continue
            soup = BeautifulSoup(path.read_bytes(), "html.parser")
            lines = [
                p.get_text(" ", strip=True) for p in soup.select(".article-body p")
            ]
            raw = "\n".join(lines)
            kind, body, _, _, day, _ = clean(raw, "story", "")
            writer.writerow(
                [url, file_hash(path), kind, day, len(body.split()), raw[:180]]
            )


if __name__ == "__main__":
    inventory()
    inspect()
