"""Cross-check the local corpus against the independent release ledger and examples."""

import csv
import gzip
import hashlib
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path("data/pile")


def require(ok, message):
    """Fail on the first inconsistent record, even under optimized Python."""
    if not ok:
        raise ValueError(message)


def main():
    """Reconcile both input vintages and verify exact counts, keys and controls."""
    with Path("data/audit/ledger.csv").open() as f:
        expected = {(x["url"], x["release"]): x["sha256"] for x in csv.DictReader(f)}
    selected = {}
    with gzip.open(ROOT / "manifest.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            url = row["url"]
            require(expected.pop((url, row["release"])) == row["sha"], url)
            if row["status"] == "usable" and row["priority"] == "1":
                require(url not in selected, url)
                selected[url] = row
    require(not expected, "Unaccounted source rows")
    unique = set()
    decisions = {}
    for file in ["transcripts", "additional", "recaps"]:
        source = pq.ParquetFile(ROOT / (file + ".parquet"))
        for batch in source.iter_batches(batch_size=256):
            for r in batch.to_pylist():
                url = r["url"]
                original = selected.pop(url)
                require(r["release"] == original["release"], url)
                require(r["source_sha256"] == original["sha"], url)
                require(r["decision"] == original["outcome"], url)
                words = r["text"].split()
                require(len(words) == r["words"], url)
                key = hashlib.sha256(" ".join(words).encode()).hexdigest()
                require(key == r["text_id"], url)
                decisions[url] = r["decision"]
                if file == "recaps":
                    require(
                        r["decision"] == "recap" and r["show_tag"] == "cost-of-freedom",
                        url,
                    )
                    require("cost of freedom recap" in r["prefix"].lower(), url)
                    require(
                        "must take responsibility" not in r["text"][:250].lower(), url
                    )
                if file == "transcripts":
                    require(r["decision"] == "dialogue", url)
                    require(key not in unique, url)
                    require("legal transcript for purposes" not in r["text"], url)
                    require("Programming Copyright" not in r["text"], url)
                    unique.add(key)
                else:
                    require(r["decision"] != "dialogue", url)
                    if r["parent"]:
                        require(decisions[r["parent"]] == "dialogue", url)
    require(not selected, "Lost candidate pages")
    dialogue = "dialogue"
    controls = {
        (
            "/transcript/bret-baier-on-the-death-of-justice-ginsburg-"
            "she-was-quite-a-figure"
        ): dialogue,
        "/transcript/160-billion-a-year-to-comply-with-irs": "recap",
        "/media/laura-biden-is-spiraling-downward": "other",
        "/transcript/gutfelds-lessons-from-the-bachelorette": "commentary",
        "/transcript/trump-clinton-getting-fair-and-balanced-media-coverage": dialogue,
        "/media/fox-news-sunday-august-25-2024": dialogue,
        "/transcript/alan-dershowitz-on-white-house-dinner-cohen-raid": dialogue,
        "/transcript/watters-world-on-the-fight-against-critical-race-theory": dialogue,
        "/transcript/does-hashtag-diplomacy-work": "boundary_review",
    }
    for url, decision in controls.items():
        require(decisions[url] == decision, url)


if __name__ == "__main__":
    main()
