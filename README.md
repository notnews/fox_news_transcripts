# Fox News Transcripts

[![Data](https://img.shields.io/badge/data-Zenodo-blue)](https://doi.org/10.5281/zenodo.25403767)
[![Code license](https://img.shields.io/badge/code-MIT-green)](LICENSE)

**[Request Fox News Transcripts V3.1 on Zenodo](https://doi.org/10.5281/zenodo.25403767)**. Sign in and describe your research project to request restricted access. Cite [doi:10.5281/zenodo.25403767](https://doi.org/10.5281/zenodo.25403767).

Start with `dialogue.parquet` for text analysis. It has 22,467 screened web texts (86,594,830 words) published in 2003–2024. A row may cover an interview, segment or longer program. Use `notice_show` for the program in the transcript notice and `comparison` to check agreement with the Fox tag. Leave unresolved shows and dates missing. For a stricter sample, select `evidence = 'fox_notice'` (22,363 texts).

Use `transcripts.parquet` for the broader 22,503-page collection. The screen sets aside 36 pages with repeated material, large overlaps or a rights footer. It also removes standalone website prompts and repeated notices. See `screen.csv` for every decision. Keep `recaps.parquet` and broadcast captions separate from web dialogue.

Compared with [V3.0](https://doi.org/10.5281/zenodo.25396628), V3.1 adds 80 transcripts and fills 384 air dates. The inclusive table preserves every V3.0 dialogue text. See `changes.csv` for the URL-level comparison. Use `recaps.parquet` separately for 1,293 edited Cost of Freedom pages. The caption supplement covers Stanford weekday recordings of The Five at 5 p.m. Eastern from 2011 through August 2024 and its 2017 move to 9 p.m. A separate sample checks 19 other programs. Consult `caption_quality.csv` before using either sample.

The Harvard Dataverse files are historical inputs for replication. Their text archives also contain articles and commentary. For new work use Zenodo, where `additional.parquet` keeps those pages separate and `manifest.csv.gz` records how each original row was handled.

Only 27 website texts qualified in 2023 and 20 in 2024. No 2025 page qualified. Read the [data dictionary](https://github.com/notnews/fox_news_transcripts/blob/31be30ae6e6e373055bf47c6b8c6b0c433ad2bea/audit/build.md) and [V3.1 validity checks](https://github.com/notnews/fox_news_transcripts/blob/31be30ae6e6e373055bf47c6b8c6b0c433ad2bea/audit/validity.md) before comparing years.

## Local 2003–2022 release candidate

The [release guide](data/README.md) describes a separate, unpublished build restricted to air dates from January 1, 2003 through December 31, 2022. It includes the schedule, recording references, transcript and date coverage, and experimental estimates of how much of a program appears online. Vanderbilt is a separate check for Fox Report. The public V3.1 record above is unchanged.

**Transcript coverage is 48.93%** for this candidate. Of 46,744 expected show-dates across 30 programs, 22,870 have at least one transcript or excerpt. The schedule includes possible preemptions. The [release guide](data/README.md#transcript-coverage) explains how to calculate coverage by show and period.

The [collection and processing code](src/fox_news_transcripts/) lives in one Python package. Start with [discovery](src/fox_news_transcripts/discover.py), [collection](src/fox_news_transcripts/scrape.py), [dialogue classification](src/fox_news_transcripts/classify.py) or [duplicate detection](src/fox_news_transcripts/deduplicate.py). The [coverage rules](src/fox_news_transcripts/coverage.py) define expected dates. [Caption comparisons](src/fox_news_transcripts/captions.py) and [extent estimates](src/fox_news_transcripts/extent.py) describe how much of each program appears online.

### Reproduce the candidate

Readers with the three downloads can [regenerate eight tables](data/scripts.md) offline. The [data dictionary](data/README.md) describes how to join the files.

Maintainers can run the following commands from the repository root with the saved collection inputs.

| Command | What it does |
|---|---|
| `make archive` | Rebuild dialogue from the reviewed source tables, regenerate expected dates and recording matches, measure caption overlap, validate and package the candidate. |
| `make archive-check` | Verify an existing build, including all four sets of coverage denominators. |
| `make duplicates` | Write potential copies and matching passages to `data/duplicates/` for review. Leaves inclusion decisions unchanged. |

The release files are `dialogue.parquet`, `metadata.zip`, `scripts.zip` and `SHA256SUMS.txt` under `data/fox_2003_2022/`. Keep the data restricted pending release review.

The build reads [program periods](data/program_periods.csv), saved V3.1 texts and recording inventories in `data/pile/`, and restricted recovery inputs in `data/audit/`. These include the four reviewed text sources, date decisions, original notice prefixes, recording crosswalks, Vanderbilt counts and saved captions. [Source locations](src/fox_news_transcripts/sources.py) and [assembly rules](src/fox_news_transcripts/export.py) document the dependencies. V3.1 alone cannot reproduce later recoveries. The [Fox Report review pairs](data/report_overlaps.csv) preserve manual evidence separately.

Git commit `1b3e60e22005d87c29256a4383cc15c4da99f9f4` preserves the earlier collection scripts and investigations. Run `git show 1b3e60e:audit/README.md` for the index of those reports and `git show 1b3e60e:pipeline/history.mk` for the retrieval and review commands. The current offline build makes no network requests.

## Data

| Release | Files | Coverage | Count | DOI |
|---|---|---|---|---|
| Combined V3.1 | Dialogue, recaps, related pages, manifest, broadcast index and separate caption sample | 2003–2024 | 22,467 screened texts | [Zenodo](https://doi.org/10.5281/zenodo.25403767) |
| Earlier collection | Parsed transcripts and raw HTML | 2003 onward | 24,530 indexed URLs | [Q2KIES](https://doi.org/10.7910/DVN/Q2KIES) |
| 2025 collection | `foxnews-transcript-urls-2025.csv.gz`, `fnc_transcripts_text_2025` text archive, raw HTML | 2003–2025 | 87,618 indexed URLs | [Q2KIES](https://doi.org/10.7910/DVN/Q2KIES) |

Both V2 indexes include articles as well as transcripts. The counts describe distinct URLs within each collection. See the [release audit](https://github.com/notnews/fox_news_transcripts/blob/31be30ae6e6e373055bf47c6b8c6b0c433ad2bea/audit/README.md) and [original scraper reconstruction](https://github.com/notnews/fox_news_transcripts/blob/31be30ae6e6e373055bf47c6b8c6b0c433ad2bea/audit/provenance.md).

For broadcast dialogue, use the [combined corpus build](https://github.com/notnews/fox_news_transcripts/blob/31be30ae6e6e373055bf47c6b8c6b0c433ad2bea/audit/build.md). It keeps partial transcripts, separates commentary and articles, and records exclusions by URL. The legacy conversion below classifies paths only. For the original V3.1 build, use the scripts in the linked revision.

## Raw collector columns

| Columns | Type | Description |
|---|---|---|
| `url`, `uid` | string | Source URL and final path segment |
| `kind` | string | Transcript, video or article inferred from the URL path |
| `title`, `dek`, `author`, `section` | string | Page or discovery metadata when available |
| `published_at` | UTC timestamp | Page publication timestamp, not necessarily the episode air date |
| `text`, `wordcount` | string, int32 | Transcript and whitespace word count; null for missing historical text files |
| `source` | string | Input filename |

Scrape JSONL also carries modification/fetch times and the resolved `source_url`, including the Wayback timestamp when used.

## Coverage and known gaps

Category discovery alone may be capped by the source; show-tag queries broaden coverage but do not prove completeness. Discovery retains the API category so mixed source kinds can be inspected. Repeated result pages cause an error rather than an endless loop. The collector defaults to transcript paths. Use `--include-stories` to inspect ordinary story candidates. Live fetch failures remain eligible for retry. Archive recovery is a separate rate-limited operation.

Historical text files join on the URL's final path segment. Publication dates can differ from dates in episode headlines. Preserve those distinctions in downstream analysis. The combined build reads both original text archives and keeps Internet Archive captions separate.

## Collection methods

| Era | Method |
|---|---|
| Combined V3.1 | Reconcile both indexes, screen text for dialogue and link possible recordings |
| Earlier collection | Discover transcript links and download HTML |
| 2025 | Article-search category plus show-tag queries; HTML-to-text notebooks |
| From 2026-09-10 | Streaming discovery checkpoint, bounded transcript fetches, raw gzip HTML, pure parsing and typed Parquet |

The historical implementation is preserved at [c2e3e3a22af47f822932adf17ca3920d58d553f4](https://github.com/notnews/fox_news_transcripts/tree/c2e3e3a22af47f822932adf17ca3920d58d553f4). New fetches write checkpoints under `data/`; reruns skip successful records and retry failures. Pure parsers read saved responses without accessing the network. Fixture provenance is in [tests/fixtures/SOURCES.md](tests/fixtures/SOURCES.md).

An interrupted, unterminated final JSONL record is removed before resuming; complete records are preserved. A valid final record missing only its newline is retained. Malformed complete lines remain errors.

## Usage

Python 3.12 or later and [uv](https://docs.astral.sh/uv/) are required. Run these commands from the repository root. Keep downloaded inputs and generated files under `data/`.

### Install

```sh
uv sync --frozen --group dev
```

### Collect

```sh
uv run fox-news-transcripts discover --max-pages 1 --no-shows
uv run fox-news-transcripts scrape --limit 5
```

### Screen dialogue after collection

Use a fresh checkpoint for this workflow. The HTML filename uses the full URL so a story and a transcript sharing the same slug cannot overwrite one another.

```sh
uv run fox-news-transcripts scrape --urls data/urls.jsonl --include-stories --out data/pages.jsonl --limit 5
uv run fox-news-transcripts classify data/pages.jsonl --out data/screen.parquet
```

Classification reads the saved HTML, including notices that text conversion removes. It records the decision in `state` for each retrieved page. Review `candidate` rows for duplication and date evidence before inclusion. This screen does not modify the release. The live scraper never falls back to automatic archive requests. The [Wayback collector](src/fox_news_transcripts/wayback.py) is specific to the saved historical recovery list and resumes known missing pages under a shared rate limit.

### Convert

```sh
uv run fox-news-transcripts to-parquet data/transcripts.jsonl --out data/transcripts.parquet
uv run fox-news-transcripts to-parquet --legacy-urls data/foxnews-transcript-urls-2025.csv.gz --legacy-text-dir data/fnc_transcripts_text_2025 --out data/legacy.parquet
```

## Development

Run the local checks:

```sh
make check
```

Run the relevant parser tests after code changes.

## Citation

Use [CITATION.cff](CITATION.cff) for the combined collection. Cite [Harvard Dataverse V2.1](https://doi.org/10.7910/DVN/Q2KIES) for historical files.

## License

Code is [MIT licensed](LICENSE). News text, abstracts, and archived pages retain their owners' rights; a code license does not grant rights to those materials. The [Dataverse DOI record](https://api.datacite.org/dois/10.7910/DVN/Q2KIES) specifies CC0 1.0 for the deposit. Consult the release for access conditions.

<!-- adjacent:start -->

## 🔗 Adjacent Repositories

- [notnews/msnbc_transcripts](https://github.com/notnews/msnbc_transcripts) — MSNBC Transcripts: 2008–2022
- [notnews/nbc_transcripts](https://github.com/notnews/nbc_transcripts) — NBC-hosted MSNBC transcripts 2008–2014
- [notnews/cnn_transcripts](https://github.com/notnews/cnn_transcripts) — CNN Transcripts 2000--2025
- [notnews/archive_news_cc](https://github.com/notnews/archive_news_cc) — Closed captions from Internet Archive TV News, 2009–2023
- [notnews/vandy_tv_news_abstracts](https://github.com/notnews/vandy_tv_news_abstracts) — TV News Abstracts and Metadata from Vanderbilt TV News Archive

_Powered by [Adjacent](https://github.com/gojiplus/adjacent)_

<!-- adjacent:end -->

## Maintenance

This is a point-in-time data collection; see the [shared maintenance policy](https://github.com/soodoku/data-repos#maintenance-policy). Run the affected parser tests when code changes and the relevant data validators when inputs or outputs change. Full-data checks and publication are explicit operations. Routine edits do not require hosted CI, Docker, a Python-version matrix, Preen or pre-commit.
