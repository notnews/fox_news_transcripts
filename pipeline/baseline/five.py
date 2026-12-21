"""Match long Five pages to Stanford slots and measure monologue overlap."""

import ast
import csv
import gzip
import re
import sys
import tarfile
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def phrases(text: str) -> set:
    """Return distinct runs of eight consecutive words."""
    words = re.findall("[a-z0-9]+", text.lower())
    return {tuple(words[i : i + 8]) for i in range(len(words) - 7)}


def slots(root: Path) -> set:
    """Use the UTC recording ID so daylight saving time and reruns are explicit."""
    dates = set()
    with gzip.open(root / "videos.csv.gz", "rt", newline="") as file:
        for row in csv.DictReader(file):
            if row["channel"] != "FOXNEWS" or row["show"] != "The Five":
                continue
            stamp = row["name"].split("_", 1)[1][:15]
            local = (
                datetime.strptime(stamp, "%Y%m%d_%H%M%S")
                .replace(tzinfo=UTC)
                .astimezone(ZoneInfo("America/New_York"))
            )
            if (
                2016 <= local.year <= 2018
                and local.weekday() < 5
                and local.strftime("%H%M%S") == "170000"
            ):
                dates.add(str(local.date()))
    return dates


def main(source: Path, out: Path) -> None:
    """Require both a show tag and a show name for long pages."""
    dates = slots(out)
    tags = {}
    with gzip.open(
        source / "foxnews-transcript-urls-2025.csv.gz", "rt", newline=""
    ) as file:
        for row in csv.DictReader(file):
            if row["publicationDate"][:4] not in {"2016", "2017", "2018"}:
                continue
            tag = (ast.literal_eval(row["category"]) if row["category"] else {}).get(
                "url"
            ) or ""
            if tag.startswith("/category/shows/the-five"):
                tags[Path(row["html_file"]).stem] = (row["publicationDate"][:10], tag)
    episodes = defaultdict(dict)
    clips = {}
    with (
        gzip.open(source / "fnc_transcripts_text_2025.tar.gz") as file,
        tarfile.open(fileobj=file, mode="r|", bufsize=262144) as tar,
    ):
        for member in tar:
            key = Path(member.name).stem
            if key not in tags or not member.name.endswith(".txt"):
                continue
            text = tar.extractfile(member).read().decode()
            date, tag = tags[key]
            if "gregs-monologue" in tag and text.strip():
                clips[key] = (date, phrases(text))
            elif len(text.split()) >= 5000 and "the five" in text[:75].lower():
                match = re.search(r"(\w+ \d+, \d{4})", text[:190])
                if match:
                    day = (
                        datetime.strptime(match[1], "%B %d, %Y")
                        .replace(tzinfo=UTC)
                        .date()
                    )
                    episodes[str(day)][key] = text
    out.mkdir(exist_ok=True, parents=True)
    with (out / "slots.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["date", "candidates", "words_if_unique", "keys"])
        for date in sorted(dates):
            pages = episodes[date]
            words = len(next(iter(pages.values())).split()) if len(pages) == 1 else ""
            writer.writerow([date, len(pages), words, "|".join(sorted(pages))])
    with (out / "overlap.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["publication_date", "clip", "fraction", "candidate"])
        for key, (date, grams) in sorted(clips.items()):
            score, match = max(
                (
                    (len(grams & phrases(t)) / len(grams), k)
                    for k, t in episodes[date].items()
                    if grams
                ),
                default=(0, ""),
            )
            writer.writerow([date, key, score, match])


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
