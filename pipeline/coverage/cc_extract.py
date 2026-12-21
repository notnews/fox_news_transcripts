"""Stream the split archive_news_cc exports and retain target Fox recordings only."""

import ast
import csv
import gzip
import hashlib
import io
import json
import lzma
import re
import sys
import time

import pyarrow.parquet as pq
import requests

from pipeline.baseline.pile import ROOT
from pipeline.coverage.extended_days import LABELS
from pipeline.recovery.show_search import available
from pipeline.recovery.sitemap_scan import SCAN

BLOCK = 64 * 1024**2


def chunks(info):
    """Read bounded ranges, retrying only interrupted transfers."""
    size = info["filesize"]
    checksum = hashlib.md5(usedforsecurity=False)
    url = f"https://dataverse.harvard.edu/api/access/datafile/{info['id']}"
    for start in range(0, size, BLOCK):
        end = min(start + BLOCK, size) - 1
        for _ in range(40):
            try:
                available()
                break
            except RuntimeError:
                time.sleep(60)
        else:
            available()
        for attempt in range(3):
            try:
                with requests.get(
                    url,
                    headers={"Range": f"bytes={start}-{end}"},
                    timeout=100,
                    stream=True,
                ) as response:
                    if (
                        response.status_code != 206
                        or response.headers.get("Content-Range")
                        != f"bytes {start}-{end}/{size}"
                    ):
                        raise ValueError(
                            (
                                response.status_code,
                                response.headers.get("Content-Range"),
                            )
                        )
                    data = response.content
                    if len(data) != end - start + 1:
                        raise ValueError("Truncated range")
                break
            except (
                requests.Timeout,
                requests.ConnectionError,
                requests.exceptions.ChunkedEncodingError,
            ):
                if attempt == 2:
                    raise
                time.sleep(20 * (attempt + 1))
        checksum.update(data)
        yield data
    if checksum.hexdigest() != info["checksum"]["value"]:
        raise ValueError("Dataverse checksum mismatch")


class Parts(io.RawIOBase):
    """Present split compressed byte ranges as a single sequential file."""

    def __init__(self, files):
        """Feed the decompressor in Dataverse split-file order."""
        self.parts = (data for f in files for data in chunks(f))
        self.buffer = memoryview(b"")

    def readable(self):
        """Expose this stream for buffered reading."""
        return True

    def readinto(self, target):
        """Return the number of bytes copied, or zero at EOF."""
        if not self.buffer:
            self.buffer = memoryview(next(self.parts, b""))
        n = min(len(self.buffer), len(target))
        target[:n] = self.buffer[:n]
        self.buffer = self.buffer[n:]
        return n


def value(field):
    """Decode byte literals printed by the 2022 and 2023 exporters."""
    if field.startswith(("b'", 'b"')) and field.endswith(field[1]):
        return ast.literal_eval(field).decode("utf-8", errors="replace")
    return field


def extract(year, *, fox=False):
    """Reject incomplete exports and duplicate target IDs."""
    meta = json.loads((SCAN / "cc_metadata.json").read_text())
    files = sorted(
        [
            x["dataFile"]
            for x in meta["data"]["latestVersion"]["files"]
            if x["label"].startswith("archive-cc-" + year + ".csv.")
        ],
        key=lambda x: x["filename"],
    )
    if not files:
        raise ValueError(year)
    known = {
        r["identifier"]: LABELS[r["show"]]
        for r in pq.read_table(ROOT / "recordings.parquet").to_pylist()
        if r["show"] in LABELS
    }
    stem = "network" if fox else "captions"
    dest = SCAN / f"{stem}_{year}.csv.gz"
    tmp = dest.with_suffix(".part")
    csv.field_size_limit(32 * 1024**2)
    ids = {}
    duplicates = []
    opener = lzma.LZMAFile if year == "2014" else gzip.GzipFile
    stream = io.BufferedReader(Parts(files))
    compressed = opener(stream) if year == "2014" else opener(fileobj=stream)
    with (
        io.TextIOWrapper(
            compressed, encoding="utf-8", errors="replace", newline=""
        ) as f,
        gzip.open(tmp, "wt", compresslevel=2) as out,
    ):
        reader = csv.reader(f)
        header = next(reader)
        key = header.index("identifier")
        col = header.index("text")
        w = csv.writer(out)
        w.writerow(["identifier", "show", "words", "text"])
        for row in reader:
            if not row:
                continue
            name = value(row[key]) if year in {"2022", "2023"} else row[key]
            if fox:
                if not re.match(r"^FOXNEWSW?_\d{8}_\d{6}_", name):
                    continue
            elif name not in known and not re.match(
                r"^FOXNEWSW?_\d{8}_\d{6}_(?:The_)?(?:FOX_Report|Glenn_Beck|"
                r"FOX_News_Watch|Kelly_File)(?:_|$)",
                name,
                re.IGNORECASE,
            ):
                continue
            if len(row) != len(header):
                raise ValueError(name)
            text = value(row[col]) if year in {"2022", "2023"} else row[col]
            digest = hashlib.sha256(text.encode()).hexdigest()
            if name in ids:
                duplicates.append((name, ids[name], digest))
                if digest == ids[name]:
                    continue
            ids[name] = digest
            w.writerow([name, known.get(name, "unmapped"), len(text.split()), text])
    if stream.read(1) or not ids:
        raise ValueError("Incomplete caption stream")
    with (
        SCAN / (f"{stem}_duplicates_{year}.csv" if fox else f"duplicates_{year}.csv")
    ).open("w") as f:
        w = csv.writer(f)
        w.writerow(["identifier", "previous", "current"])
        w.writerows(duplicates)
    tmp.replace(dest)


if __name__ == "__main__":
    extract(sys.argv[1], fox=sys.argv[2:] == ["--fox"])
