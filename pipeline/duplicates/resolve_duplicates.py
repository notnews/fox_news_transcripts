"""Adjudicate isolated copy pairs against recordings, preserving all source rows."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from pipeline.baseline import copy_evidence, dialogue
from pipeline.coverage.selection import file_hash

OUT = Path("data/audit/duplicates")
ROOT = dialogue.ROOT


def read(path):
    """Read a diagnostic table."""
    with path.open() as f:
        return list(csv.DictReader(f))


def winner(a, b, scores):
    """Require both texts to favor the same recording over their own alternative."""
    for keep, drop in [(a, b), (b, a)]:
        if (
            scores.get((keep, "own"), 0) >= 0.20
            and scores.get((keep, "other"), 1) <= 0.02
            and scores.get((drop, "own"), 1) <= 0.02
            and scores.get((drop, "other"), 0) >= 0.20
        ):
            return keep
    return None


def isolated(pairs):
    """Avoid resolving chains or competing matches by transitivity."""
    neighbors = defaultdict(set)
    for row in pairs:
        if row["kind"] in {"normalized_copy", "near_copy", "contained"}:
            a, b = row["url_a"], row["url_b"]
            neighbors[a].add(b)
            neighbors[b].add(a)
    return {
        a: b
        for a, group in neighbors.items()
        for b in group
        if len(group) == len(neighbors[b]) == 1
    }


def main():
    """Build an alternate view, keeping the release and its screen intact."""
    pairs = read(OUT / "pairs.csv")
    links = isolated(pairs)
    copy_evidence.compare(links, OUT / "evidence.csv")
    good = {
        r["identifier"] for r in read(ROOT / "caption_quality.csv") if not r["flags"]
    }
    scores = {}
    for r in read(OUT / "evidence.csv"):
        if r["identifier"] in good and int(r["web_phrases"]):
            k = r["url"], r["side"]
            scores[k] = max(scores.get(k, 0), int(r["matches"]) / int(r["web_phrases"]))
    restore, withhold = set(), set()
    previous = {r["url"]: r["reasons"] for r in read(ROOT / "screen.csv")}
    with (OUT / "decisions.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["url_a", "url_b", "kind", "action", "preferred_url"])
        for r in pairs:
            a, b, kind = r["url_a"], r["url_b"], r["kind"]
            keep = None
            action = "no_action"
            if kind in {"normalized_copy", "near_copy"}:
                withhold.update([a, b])
                action = "review_copy"
                if links.get(a) == b:
                    keep = winner(a, b, scores)
                    if keep and previous[keep] in {"", "cross_page_overlap"}:
                        restore.add(keep)
                        withhold.remove(keep)
                        action = "caption_preference"
                    else:
                        keep = None
            elif kind == "contained":
                action = "review_excerpt"
            elif kind == "passage":
                action = "flag_passage"
            writer.writerow([a, b, kind, action, keep])
    dialogue.main(OUT, restore, withhold)
    current = {r["url"]: r["included"] for r in read(OUT / "screen.csv")}
    kept = {u for u, included in current.items() if included == "True"}
    if current.keys() != previous.keys() or restore - kept or kept & withhold:
        raise ValueError("Output contradicts pair decisions or source keys")
    files = [
        ROOT / name
        for name in [
            "transcripts.parquet",
            "programs.parquet",
            "screen.csv",
            "text_quality.csv",
            "captions.parquet",
            "show_sample.parquet",
            "caption_quality.csv",
        ]
    ] + [
        OUT / name
        for name in [
            "candidates.csv",
            "pairs.csv",
            "passages.csv",
            "decisions.csv",
            "evidence.csv",
            "screen.csv",
            "dialogue.parquet",
        ]
    ]
    report = {
        "pairs": Counter(r["kind"] for r in pairs),
        "included": len(kept),
        "sha256": {str(path): file_hash(path) for path in files},
    }
    (OUT / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
