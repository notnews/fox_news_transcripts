"""Retrieve and score potential copies, retaining evidence for review."""

import argparse
import csv
import hashlib
import re
import zlib
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import pyarrow.parquet as pq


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


def resolve(rows, overlaps, old_ids):
    """Prefer a longer direct match only within the same program and date."""
    candidates = {r["url"]: r for r in rows if r["state"] == "candidate"}
    kept = set()
    decisions = {}
    for url, row in sorted(
        candidates.items(), key=lambda item: (-item[1]["words"], item[0])
    ):
        links = overlaps.get(url, [])
        if row["text_id"] in old_ids or any(
            u not in candidates
            or candidates[u]["notice_show"] != row["notice_show"]
            or candidates[u]["air_date"] != row["air_date"]
            for u in links
        ):
            decisions[url] = ("overlap_review", "")
        elif matches := sorted(kept.intersection(links)):
            decisions[url] = ("same_day_copy", matches[0])
        elif links and not all(candidates[u]["words"] <= row["words"] for u in links):
            decisions[url] = ("overlap_review", "")
        else:
            kept.add(url)
            decisions[url] = ("retain", "")
    return decisions


def tokens(text):
    """Ignore capitalization and punctuation, including speaker-label punctuation."""
    return re.findall(r"[^\W_]+", text.casefold())


def windows(words, n):
    """Represent a phrase as a tuple so word boundaries remain explicit."""
    return zip(*(words[i:] for i in range(n)), strict=False)


def sample(words):
    """Keep the same eighth of five-word phrases wherever they occur."""
    result = set()
    for gram in windows(words, 5):
        key = zlib.crc32(" ".join(gram).encode())
        if key % 8 == 0:
            result.add(key)
    return result


def batches(path, reference):
    """Place queries first so reference-to-reference pairs can be skipped."""
    references = reference if isinstance(reference, list) else [reference]
    for source in [path, *references]:
        if source is not None:
            yield from pq.ParquetFile(source).iter_batches(128, columns=["url", "text"])


def retrieve(path, reference=None):
    """Sparse multiplication counts shared samples without a dense pair matrix."""
    import numpy as np
    from scipy.sparse import csr_matrix

    ids = []
    exact = defaultdict(list)
    offsets = [0]
    indices = []
    n_queries = pq.ParquetFile(path).metadata.num_rows
    for b in batches(path, reference):
        for r in b.to_pylist():
            words = tokens(r["text"] or "")
            if words:
                exact[hashlib.sha256(" ".join(words).encode()).digest()].append(
                    len(ids)
                )
            ids.append(r["url"])
            features = sample(words)
            indices.append(np.fromiter(features, dtype=np.uint32))
            offsets.append(offsets[-1] + len(features))
    if not ids or not all(ids) or len(set(ids)) != len(ids):
        raise ValueError("Expected nonempty unique URL keys")
    candidates = {
        pair: 0 for group in exact.values() for pair in combinations(group, 2)
    }
    vocab, columns = np.unique(np.concatenate(indices), return_inverse=True)
    sizes = np.diff(offsets)
    matrix = csr_matrix(
        (np.ones(len(columns), dtype=np.int32), columns, offsets),
        shape=(len(ids), len(vocab)),
    )
    del indices, columns
    # Ignore ubiquitous boilerplate only during retrieval. A hash collision
    # can nominate a pair, but verification always uses the original words.
    transpose = matrix.T.tocsr()
    common = np.diff(transpose.indptr) > max(100, len(ids) // 100)
    matrix.data[common[matrix.indices]] = 0
    matrix.eliminate_zeros()
    for start in range(0, n_queries, 512):
        block = (matrix[start : min(start + 512, n_queries)] @ transpose).tocoo()
        left = block.row + start
        keep = (
            (left < block.col)
            & (block.data >= 3)
            & (
                (block.data >= 24)
                | (block.data >= 0.10 * np.minimum(sizes[left], sizes[block.col]))
            )
        )
        for i, j, hits in zip(
            left[keep], block.col[keep], block.data[keep], strict=True
        ):
            candidates[int(i), int(j)] = int(hits)
    return [
        (ids[i], ids[j], count)
        for (i, j), count in sorted(candidates.items())
        if i < n_queries
    ]


def verify(a, b):
    """Verify both containment directions and recover exact contiguous blocks."""
    from rapidfuzz.distance import LCSseq

    x, y = set(windows(a, 8)), set(windows(b, 8))
    common = len(x & y)
    ca = common / len(x) if x else 0
    cb = common / len(y) if y else 0
    blocks = [
        (op.src_start, op.src_end, op.dest_start, op.dest_end)
        for op in LCSseq.opcodes(a, b)
        if op.tag == "equal" and op.src_end - op.src_start >= 8
    ]
    longest = max((end - start for start, end, _, _ in blocks), default=0)
    if a == b and a:
        kind = "normalized_copy"
    elif min(ca, cb) >= 0.90:
        kind = "near_copy"
    elif max(ca, cb) >= 0.80:
        kind = "contained"
    elif longest >= 50 or max(ca, cb) >= 0.25:
        kind = "passage"
    else:
        kind = "weak"
    return (
        kind,
        ca,
        cb,
        common / max(1, len(x | y)),
        longest,
        sum(e - s for s, e, _, _ in blocks),
    ), blocks


def main():
    """Checkpoint retrieval and write pair scores and zero-based word offsets."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, nargs="+")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    candidates = retrieve(args.input, args.reference)
    with (out / "candidates.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["url_a", "url_b", "sample_hits"])
        w.writerows(candidates)
    wanted = {u for a, b, _ in candidates for u in (a, b)}
    docs = {}
    for batch in batches(args.input, args.reference):
        for r in batch.to_pylist():
            if r["url"] in wanted:
                docs[r["url"]] = r["text"]
    with (out / "pairs.csv").open("w") as f, (out / "passages.csv").open("w") as g:
        scores, spans = csv.writer(f), csv.writer(g)
        scores.writerow(
            [
                "url_a",
                "url_b",
                "kind",
                "containment_a",
                "containment_b",
                "jaccard",
                "longest_block",
                "aligned_words",
            ]
        )
        spans.writerow(["url_a", "url_b", "start_a", "end_a", "start_b", "end_b"])
        for a, b, _ in candidates:
            metrics, blocks = verify(tokens(docs[a]), tokens(docs[b]))
            scores.writerow([a, b, *metrics])
            spans.writerows((a, b, *block) for block in blocks)


if __name__ == "__main__":
    main()
