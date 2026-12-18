# Fox News Transcripts, version 3.0

Gaurav Sood. [Zenodo V3](https://doi.org/10.5281/zenodo.25396628) builds on [Harvard Dataverse V2.1](https://doi.org/10.7910/DVN/Q2KIES). Research access only. Credit the Internet Archive for the caption supplement and Stanford Cable TV News Analyzer for recording metadata. The historical files remain in Dataverse.

The 22,423 retained texts contain 86,622,048 whitespace-separated words. Of these texts, 21,859 have an extracted air date, 3,151 carry a partial designation, and 8,223 reach 5,000 words. The earlier collection supplies 2,880 texts that the preference rule could not take from the refresh. Only 27 pages in 2023 and 20 in 2024 qualified. The collection cannot establish trends across all broadcasts by itself.

## Reading the files

Place the downloaded files together in `data/pile/`. Read the first rows with Python and PyArrow.

```python
import pyarrow.parquet as pq

pages = pq.read_table("data/pile/transcripts.parquet")
print(pages.num_rows)  # 22423
print(pages.select(["title", "air_date", "notice", "words"]).slice(0, 3))
```

Use `data/pile/transcripts.parquet` for broadcast dialogue. A row represents one retained web text. It may be a segment, interview or longer program. A page is not necessarily an episode. The availability of text changes sharply over time. The companion files let researchers choose other units without losing the original evidence.

## Rebuild

Use the two URL indexes and two text archives in [Dataverse V2](https://doi.org/10.7910/DVN/Q2KIES) under their original names in `data/v2/`. Compare checksums with the deposit. Run from the repository root. Extract `fox-v3-code.tar.gz` and see `audit/README.md` for the original audit. To verify the download, run `shasum -a 256 -c SHA256SUMS.txt` in the download directory before rebuilding.

```sh
uv run python audit/release.py data/v2 data/audit
uv run python audit/index_text.py
uv run python audit/pile.py
uv run audit/export.py
uv run python audit/verify_pile.py
```

For the optional caption supplement put [Stanford videos.csv.gz](https://github.com/notnews/stanford_tv_news/blob/main/data/videos.csv.gz) in `data/audit/` and use the adjacent [archive_news_cc](https://github.com/notnews/archive_news_cc) checkout at commit `3fef071d150e87fedc9033e28618e155351e636d`. Live caption results can change.

```sh
uv run python audit/five.py data/v2 data/audit
uv run --no-sync --with ../archive_news_cc python audit/captions.py
uv run python audit/caption_matches.py
uv run python audit/broadcasts.py
```

The raw caption pages are cached in `data/pile/archive/`. The SQLite database, candidates Parquet and sources CSV are intermediate files. Treat the outputs as restricted local derivatives. The original notices remain available in the deposit and in the boundary fields.

## Rules and fields

The manifest (`manifest.csv.gz`) starts with all 112,148 source rows. Its unique key is (release, url). Match each URL to its vintage's text file using the indexed HTML filename stem. Preserve every status. Blank hash means no file. Empty text has the SHA-256 of empty bytes. A filename serving multiple URLs within a vintage is ambiguous and excluded. Among usable copies of a URL, prefer the refresh and fall back to the earlier release. This choice favors consistency and may miss improvements in the earlier copy. The exact original category, filename stem, hash and selection priority are available for checking that choice.

For each of the 46,722 usable URLs, the two Parquet files share a schema. Join to the manifest using release and url. Use the URL as recorded, usually a relative Fox path. All fields are strings except the date, count, fraction and flag.

- `title`, `published` and `tag` come from the index. The publication timestamp is retained as written. `show_tag` is the path component following shows or blank. It is a hint and can be wrong. `source_sha256` identifies original bytes.
- `text` contains the dialogue or supplementary page. `prefix` and `suffix` retain trimmed material after whitespace normalization. The cleaner handles the XHTML example and split speaker labels. It removes recognized notices and some promos. Stage directions, clips, commercial markers and some site text can remain. Untagged openings can be lost where the first recognizable speaker is used as the boundary.
- `notice` records Fox's wording (rush, partial, complete, full or unspecified). `air_date` is a date read from the opening notice, null when unrecognized. Publication dates never fill this field. Source errors can persist. `words` counts whitespace-separated tokens and `long_page` indicates at least 5,000. This is a descriptive cutoff, not a completeness judgment.
- `kind` records the initial content class. All dialogue requires two apparent speaker labels, the first within 650 characters, and at least 40 remaining words. The field `evidence` distinguishes 22,319 pages with an explicit opening notice (`fox_notice`) and 104 interviews without one (`cavuto_interview`). The latter require the Your World interview tag, a transcript URL, opening Cavuto host credit, another apparent speaker in the first two labels, at least two more Cavuto turns, and a recognized footer. Restrict to fox_notice to exclude these interviews. These are conservative screening choices. They can miss monologues and unusual typography. Pages with suspect remaining notices or a removed suffix over 900 characters go to boundary_review, except for the verified author bio format containing “Story tips and ideas”.
- `decision` determines the file. Only dialogue enters transcripts. In `additional.parquet`, commentary uses selected monologue tags, review covers unresolved transcript paths or short candidates, and other includes related reporting. These are triage groups. Boundary review, identical and overlap rows retain candidate text and boundaries. For raw data always use the referenced source bytes.
- `text_id` hashes text with whitespace collapsed. Equal hashes are retained once. Among pages with an extracted air date, process longer pages first. If at least 80% of a page's distinct eight-word sequences occur in another retained page that day, keep it separately with the matching `parent` URL and `fraction`. Matching ignores case and punctuation and uses ASCII letters and digits. A shared excerpt can be genuine. Missing dates, misdated broadcasts and lightly edited duplicates can escape detection.
- `coverage.csv` groups retained documents by publication year. Years without any positive pages are omitted. The 2025 index has no qualifying 2025 documents.
- `captions.parquet` has one row per Internet Archive identifier, Eastern date, raw snippet text, word count and error. Filter to positive words. The sample targets 102 weekday 5 p.m. Eastern Five dates without a long match in the refresh audit, including dates later recovered in the combined collection. Captions can contain ads and adjacent shows. The companion caption_dates.csv lists long pages whose notice mentions The Five on each retrieved date. Zero matches can also indicate failed date extraction. Do not append captions blindly to transcripts.


## Recording index

`recordings.parquet` contains 109,524 distinct Fox recording IDs from [Stanford](https://tvnews.stanford.edu/data). Each `identifier` is an Internet Archive item. Append it to https://archive.org/details/ or use it to join the [existing archive captions](https://doi.org/10.7910/DVN/OAJJHI). The 2023 collection file archive-cc-2023-all-nc.csv.gz includes original and processed caption fields. Check text quality before using them.

`show` is Stanford's label. `start_utc` comes from the recording ID. `date_eastern` and `time_eastern` use New York local time. `show_tag` is a conservative lookup defined in audit/broadcasts.py. Unmapped shows have a null tag. `candidate_urls` lists retained pages with a corresponding tag and notice date. For Your World, both Fox tags map to one program. The 22,313 recordings with candidates link to 15,795 distinct pages. These are possible matches. A rerun can match the same page more than once, tags sometimes disagree with the text, and empty lists can mean missing dates or unmapped names. Never count these links as independent transcripts.

## What was set aside

Of 46,722 distinct candidate URLs, 24,299 are in additional.parquet. There are 16,181 other pages, 5,539 tagged commentaries, 2,513 unresolved pages, 24 suspect boundaries, 23 overlapping pages and 19 identical copies. The manifest separately accounts for all missing, empty, ambiguous and superseded source rows. The automated screen is conservative and has no manually estimated error rate.


## Input hashes

SHA-256 checksums identify the exact four Dataverse files and Stanford index used in this build.

```text
ff64df81bb4ae4be7e94e8afff6904388661f4a5d9b55cbb4e782089a1422219  data/v2/fnc_transcripts_text_2025.tar.gz
a9f4880eb8c55bd225205488e51f1d5aff8f1dea729b1a2974b9152d38c03019  data/v2/foxnews-transcript-text.tar.gz
25f28d05fdf4457068170b8bb92528a99a1840213cc62133e9c7cd88f2b81a15  data/v2/foxnews-transcript-urls-2025.csv.gz
64d87fcb2b81cee682af2c6173793b75d5b7ed77af717a236eb939221db5cc54  data/v2/foxnews-transcript.csv.gz
90c4f34739b8f61217d1bf0e698e5a61306f0bf5e68375106ee9d468d94cffa8  data/audit/videos.csv.gz
```
