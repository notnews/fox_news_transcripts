"""Trace each live and archived attempt to the final retention decision."""

import json

from pipeline.recovery.fetch_recovery import frame, read
from pipeline.recovery.recovery_results import read_csv, write_csv
from pipeline.recovery.story_frame import STORIES
from pipeline.recovery.wayback_recovery import CACHE


def main():
    """Keep earlier sitemap misses and ordinary-title candidates distinguishable."""
    first = {
        r["url"]: r["decision"] for r in read_csv(STORIES.parent / "decisions.csv")
    }
    new = {r["url"]: r for r in read_csv(STORIES / "decisions.csv")}
    ordinary = [r["path"] for r in read_csv(STORIES / "frame.csv")]
    if set(ordinary) & first.keys() or set(first) != set(frame()):
        raise ValueError("Source frames disagree")
    attempts = []
    for url in [*first, *ordinary]:
        live = read(url)
        previous = live.get("previous", [])
        path = CACHE / (url.replace("/", "_") + ".json")
        capture = json.loads(path.read_text()) if path.exists() else {}
        decision = new.get(url, {})
        retrieval = decision.get("retrieval", "sitemap")
        if retrieval == "wayback" and (
            live["status"] not in (404, 410) or capture.get("status") != 200
        ):
            raise ValueError(f"No validated snapshot for {url}")
        attempts.append(
            {
                "url": url,
                "frame": "sitemap" if url in first else "ordinary",
                "first_status": previous[0]["status"] if previous else live["status"],
                "fox_attempts": len(previous) + 1,
                "fox_status": live["status"],
                "fox_fetched_at": live["fetched_at"],
                "wayback_status": capture.get("status", ""),
                "replay": capture.get("requested", ""),
                "retrieval": retrieval,
                "decision": decision.get("decision", first.get(url, "")),
            }
        )
    write_csv("retrieval.csv", attempts, STORIES)


if __name__ == "__main__":
    main()
