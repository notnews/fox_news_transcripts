# Post-collection duplicate checks

A web page can reproduce another page, contain one interview from a longer episode, or quote a clip used on another day. Removing every page with shared words would discard real coverage. The pipeline saves all candidate pairs, measures how much of each page overlaps and uses independent caption evidence to choose between near copies.

## Run

Run `make duplicates` from the repository root after building the V3.1 tables. It reads `transcripts.parquet`, `programs.parquet`, `text_quality.csv`, `screen.csv`, `caption_quality.csv`, `captions.parquet` and `show_sample.parquet` from `data/pile/`. It overwrites only its local outputs in `data/audit/duplicates/`. Keep the same access restrictions as the source data. `manifest.json` records input and output hashes. Use the two stages together so scores and source texts agree.

Run `make check-duplicates` to compare against the historical exclusions in `additional.parquet`, old overlap flags and released `dialogue.parquet`. This regression check assumes the same release. Review differences before changing its reference population.

For another collection, run just the detector with a Parquet file containing unique, nonempty string keys in `url` and strings in `text`. Choose a separate output directory.

```sh
uv run --frozen --group duplicates python -m pipeline.duplicates.duplicates --input pages.parquet --out results
```

The second stage is specific to Fox. It uses the existing website cleaning rules in `dialogue.py` and caption comparisons in `copy_evidence.py`.

## What the detector does

1. Split case-folded text into runs of Unicode letters and numbers. Exact normalized texts enter automatically. Otherwise retain distinct five-word phrases whose CRC32 is divisible by eight. Ignore hashes occurring on more than the larger of 100 pages and 1% of pages when counting hits. [SciPy sparse matrix multiplication](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csr_matrix.html) counts hits in batches. Require at least three hits and either 24 hits or 10% of the smaller original sample. This gives a reproducible count for each candidate without tuning a probabilistic index. [MinHash LSH Ensemble](https://ekzhu.com/datasketch/documentation.html) is an alternative for containment retrieval if the index outgrows memory. [Passim](https://github.com/dasmiq/passim) needs a Spark environment.
2. Recheck the original words of every candidate. For each side, divide shared distinct eight-word phrases by that side's distinct eight-word phrases. Jaccard uses the union as denominator. [RapidFuzz](https://rapidfuzz.github.io/RapidFuzz/Usage/distance/LCSseq.html) aligns words in order. Save equal runs of eight or more words. A run is one part of an alignment. Repeated phrases can have multiple valid alignments.
3. Classify in order. Identical normalized sequences are copies. At least 90% coverage on **both** sides is a near copy. At least 80% on either side is containment. At least 25% on either side or an aligned run of 50 words is a shared passage. Other candidates are weak. These thresholds are working rules. A collision can nominate a pair but cannot verify it. Short excerpts, common openings, edited text and paraphrases can be missed. No semantic similarity is inferred.

## Decisions and files

- `candidates.csv` records sample hits. `pairs.csv` records both fractions, Jaccard, longest aligned block and total words in saved blocks. `passages.csv` uses zero-based word positions with exclusive ends in the **inclusive source**, before website cleanup. Recover a span with `tokens(text)[start:end]` from `pipeline.duplicates.duplicates`.
- `decisions.csv` records the action and any preferred URL. Whole copies and near copies are withheld unless an isolated pair has clear caption support. If either page also has another copy or containment partner, leave the group unresolved. A passage flag alone changes nothing. Containment goes to review and keeps the published screen. The pipeline never splices out words or infers a new air date.
- `evidence.csv` compares each isolated page against recordings associated with both notices. For each side use the highest fraction of distinct web five-word phrases matched by one recording with blank quality flags. The Fox caption matcher uses lowercase ASCII letters and digits. Both web pages must match at least 20% on the preferred side and at most 2% on the other. Missing evidence cannot count as zero. These are conservative operating thresholds chosen after inspection. Captions corroborate a broadcast, but cannot distinguish every repost, replay or title error.
- `screen.csv` accounts for every URL. The alternate `dialogue.parquet` restores only preferred pages that pass the other cleaning rules. It retains source conflicts and the original dates. Use the published screen for reproducing V3.1.

## Observed results on V3.1

Of 253,181,253 possible pairs among 22,503 pages, 1,034 reached verification. Ten were near copies, six were containments, 558 shared passages and 460 were weak. All 17 distinct earlier flags were recovered. The 557 additional passage pairs illustrate reuse. For example, the August 22 and 23, 2019 Martha MacCallum pages share a 2,448-word aligned run but only about 34% and 35% of their distinct eight-word phrases. Both remain. Two hundred words of shared material could be an interview, a repeated introduction or a quoted clip.

The March 12, 2018 Ingraham page matches 12 of 7,737 phrases on March 12 and 5,815 on March 13. The March 13 page matches 12 of 7,730 and 5,815 respectively. Keep March 13. Across ten near-copy pairs, nine have a preferred page. The Tucker Carlson pair involving February 26, 2019 lacks the other recording. Both stay out. The February 7, 2022 Special Report and The Five restorations have conflicting Cost of Freedom tags. The Five begins with a handoff from Your World before Jesse Watters introduces the program. Do not attribute every line to the named host.

The alternate table has 22,476 rows. All 22,467 previously retained URL and text ID combinations remain. The regression sample includes 42 earlier exclusions, their parents and 1,000 additional pages. Retrieval found all 42 known links. Of these, 19 normalized copies, 19 near copies and four contained excerpts were identified. The old labels were also based on text similarity. This checks known cases and cannot estimate population recall or precision. See `regression.json` for the exact restored URLs.

For incremental collection add `--reference existing.parquet` to the detector command. It searches within the new batch and against the disjoint reference URLs, skipping pairs internal to the reference. The combined collection sets the common-phrase threshold.
