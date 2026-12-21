import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from pipeline.duplicates.duplicates import retrieve, tokens, verify
from pipeline.duplicates.resolve_duplicates import isolated, winner


def test_shortlist_and_spans(tmp_path):
    text = " ".join(f"w{i}" for i in range(350))
    docs = [
        text,
        text.replace("w100 ", "different "),
        "start " + text + " " + text.replace("w", "y"),
        text.replace("w", "z"),
        "A, b!",
        "a B",
        "",
        "",
    ]
    path = tmp_path / "docs.parquet"
    pq.write_table(pa.table({"url": list("abcdefgh"), "text": docs}), path)
    pairs = {(a, b) for a, b, _ in retrieve(path)}
    assert pairs == {("a", "b"), ("a", "c"), ("b", "c"), ("e", "f")}
    for index, kind in [(1, "near_copy"), (2, "contained"), (3, "weak")]:
        x, y = tokens(text), tokens(docs[index])
        scores, blocks = verify(x, y)
        assert scores[0] == kind
        for i, j, k, m in blocks:
            assert x[i:j] == y[k:m]
    assert verify(tokens(docs[4]), tokens(docs[5]))[0][0] == "normalized_copy"


def test_shared_clip():
    clip = list(map(str, range(80)))
    a = clip + [f"one{i}" for i in range(600)]
    b = clip + [f"two{i}" for i in range(600)]
    metrics, _ = verify(a, b)
    assert metrics[0] == "passage"
    assert metrics[4] == 80


def test_duplicate_keys(tmp_path):
    path = tmp_path / "docs.parquet"
    pq.write_table(pa.table({"url": ["a", "a"], "text": ["1", "2"]}), path)
    with pytest.raises(ValueError, match="unique"):
        retrieve(path)


def test_no_transitive_action():
    rows = [
        {"url_a": a, "url_b": b, "kind": "near_copy"} for a, b in ["ab", "bc", "de"]
    ]
    assert isolated(rows) == {"d": "e", "e": "d"}


def test_require_both_recordings_and_reject_rebroadcast():
    scores = {
        ("a", "own"): 0.4,
        ("a", "other"): 0.01,
        ("b", "own"): 0.01,
        ("b", "other"): 0.4,
    }
    assert winner("b", "a", scores) == "a"
    scores["b", "own"] = 0.45
    assert winner("a", "b", scores) is None
    del scores["b", "own"]
    assert winner("a", "b", scores) is None


def test_reference_skips_existing_pairs(tmp_path):
    query = tmp_path / "query.parquet"
    base = tmp_path / "base.parquet"
    pq.write_table(pa.table({"url": ["a"], "text": ["identical"]}), query)
    pq.write_table(pa.table({"url": ["b", "c"], "text": ["identical"] * 2}), base)
    assert retrieve(query, base) == [("a", "b", 0), ("a", "c", 0)]
