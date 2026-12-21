"""Compare show-name targeting with a fixed random sample of ordinary Fox titles."""

import csv
import hashlib
import re

from pipeline.recovery.fetch_recovery import RAW, fetch
from pipeline.recovery.recovery import OUT

STORIES = OUT / "ordinary"
SHOW = re.compile(
    r"(?:^|-)(?:fox-news-sunday|fns|hannity|colmes|oreilly|cavuto|greta|"
    r"fox-news-watch|big-story|beltway-boys|on-the-record|special-report|"
    r"your-world|journal-editorial-report)(?:-|$)"
)


FOLLOW_UP = re.compile(
    r"(?:^|-)(?:glenn-beck|all-star-panel|brit-hume|fox-all-stars|"
    r"john-gibson|shepard-smith|greg-gutfeld|geraldo-rivera|john-kasich|"
    r"fox-news-live|van-susteren|fox-friends|fox-and-friends|"
    r"interview-with|exclusive-interview|on-fnc|red-eye|studio-b)(?:-|$)"
)


def select(paths):
    """Sample first, allowing a random draw to be a targeted page too."""
    random = set(sorted(paths, key=lambda p: hashlib.sha256(p.encode()).digest())[:300])
    return [
        {
            "path": p,
            "random": p in random,
            "named": bool(SHOW.search(p[7:])),
            "follow_up": bool(FOLLOW_UP.search(p[7:])),
        }
        for p in sorted(paths)
        if p in random or SHOW.search(p[7:]) or FOLLOW_UP.search(p[7:])
    ]


def main():
    """Freeze both groups and store the HTML in the shared recovery cache."""
    STORIES.mkdir(exist_ok=True)
    RAW.mkdir(exist_ok=True)
    with (OUT / "inventory.csv").open() as f:
        paths = [
            r["path"]
            for r in csv.DictReader(f)
            if r["group"] == "other_story"
            and r["control"] == "False"
            and r["known_slug"] == "False"
        ]
    rows = select(paths)
    if len(set(paths)) != len(paths) or not all(
        re.fullmatch("/story/[a-z0-9-]+", r["path"]) for r in rows
    ):
        raise ValueError("Check sitemap keys")
    with (STORIES / "frame.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    rows.sort(
        key=lambda r: (not r["random"], hashlib.sha256(r["path"].encode()).digest())
    )
    # Serial resume avoids a burst of retries if the origin is rejecting requests.
    for row in rows:
        fetch(row["path"])


if __name__ == "__main__":
    main()
