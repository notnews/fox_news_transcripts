# Fox News Transcripts, version 3.1

Gaurav Sood. [Zenodo V3.1](https://doi.org/10.5281/zenodo.25403767) builds on [Harvard Dataverse V2.1](https://doi.org/10.7910/DVN/Q2KIES). Research access only. Credit the Internet Archive for the caption supplement and Stanford Cable TV News Analyzer for recording metadata. The historical files remain in Dataverse.

For a first analysis use **dialogue.parquet**. For a walkthrough of the show consistency checks and known omissions see `audit/validity.md` in the source archive or [read it on GitHub](https://github.com/notnews/fox_news_transcripts/blob/main/audit/validity.md).

## Changes from [V3.0](https://doi.org/10.5281/zenodo.25396628)

V3.1 retains all 22,423 earlier dialogue texts unchanged. It moves 80 pages from review into dialogue (246,321 words), fills 384 missing air dates and separates 1,293 edited recaps. `changes.csv` contains 1,757 URLs where the decision, date, word count or normalized text hash changed. Suffixes 30 and 31 refer to the two releases. Join by URL. The comparison covers web pages only.

The 22,503 retained texts contain 86,868,369 whitespace-separated words. Of these texts, 22,323 have an extracted air date, 3,154 carry a partial designation, and 8,242 reach 5,000 words. The earlier collection supplies 2,885 texts that the preference rule could not take from the refresh. Only 27 pages in 2023 and 20 in 2024 qualified. The collection cannot establish trends across all broadcasts by itself.

## Reading the files

Start with `dialogue.parquet`. Each row is one screened web text. It can be a segment, interview or longer program. Treat the number of web pages and the number of airings as different quantities. Place the downloaded files in `data/pile/`.

```python
import pyarrow.parquet as pq

pages = pq.read_table("data/pile/dialogue.parquet")
print(pages.num_rows)  # 22467
print(pages.select(["url", "notice_show", "air_date", "words"]).slice(0, 3))
```

### Choosing a table

- `transcripts.parquet` is the inclusive website collection. It preserves the V3.0 texts. `recaps.parquet` holds edited summaries. `additional.parquet` holds other pages. These three tables partition 46,722 candidate URLs. Their common fields are defined below.
- `dialogue.parquet` is a screened subset of transcripts with cleaned text, 22,467 URLs and 86,594,830 words. Never append it to transcripts. Join on URL to recover the title, raw boundaries, original category and provenance. Its `text_id` and `words` describe the screened text. The 22,363 rows with explicit notices include 3,151 marked partial. The other 104 rows are Cavuto interviews. There are 22,287 notice dates and 22,253 rows with both a date and recognized program.
- `screen.csv` records `included`, pipe-separated exclusion reasons, words removed by line cleanup and the resulting `dialogue_id` for each source URL. The screen omits 26 pages sharing at least 80% of distinct eight-word phrases with another page, nine with at least 10% internal repetition and one with a rights footer. If both pages qualify, both stay out. Genuine excerpts and rebroadcasts can also cross these thresholds. For 575 included pages, it removes a total of 6,278 words from standalone click prompts and repeated notices. All originals remain in transcripts.
- `text_quality.csv` gives one row per transcript URL. `repeated_fraction` is the fraction of eight-word windows beyond their first occurrence in the page. For cross-page comparison, keep distinct windows with CRC32 modulo 64 equal to zero. `sample_size` counts these windows. For pairs sharing at least three sampled windows and 40% of the smaller sample, recompute exact overlap with all windows. `overlap_url` gives the strongest other page where at least half of the current page's distinct windows recur, and `overlap_fraction` gives that share. Blank means no qualifying candidate found. Short texts can escape this screen. `ends_in_dash` and `boilerplate_hits` are review hints. A dash can mark interruption, and speakers can say “subscribe to” in conversation.
- `programs.parquet` contains the 22,503 inclusive URLs with `notice_show` from a fixed vocabulary in pipeline/baseline/shows.py, the original `show_tag`, `comparison` and all same-show, same-Eastern-date `recording_ids` from the notice match. Explode the list before joining recordings on identifier. `agree` includes both Your World tags. `shared_tag` identifies Hannity & Colmes under Hannity. `conflict` means labels differ, `missing_tag` means only the notice resolved, and `unresolved` means no unique show was found in the notice. Never substitute the tag automatically. The notice itself can be wrong.

### Comparing programs

`dialogue_year.csv` counts screened pages by notice show and air year. `show_year.csv` does the same before screening. Unresolved shows and undated pages cannot enter those counts. `long_pages` counts pages reaching 5,000 words, `partial` counts explicit partial notices, `lag_flags` counts lags outside −1 to 30 days. `both`, `web_only` and `recorded_only` count distinct dates in both sources or just one. A recorded date may include a rerun. A web-only date can lie outside Stanford coverage.

`show_slots.csv` breaks mapped recordings down by Eastern start time. `recordings` counts IDs, `recorded_dates` counts distinct dates and `web_overlap_dates` counts dates with an inclusive same-show page regardless of the exact airing. `stanford_year.csv` retains all original Stanford show labels by year. A blank overlap for an unmapped show is unknown. A zero means a mapping existed but no screened date matched.

`mix.csv` compares 2016–2018 mean screened page length by show or by show and slot. For slots, require exactly one distinct recorded start time at or after 6 a.m. Eastern for that program and day. This is a possible airing. `minimum` is the required page count in **each** of the three years. Zero allows all available groups. `members` lists the contributing groups. `observed_mean` weights every page equally. `fixed_mean` applies each group's 2016 page share to the current year's group mean, only for groups present throughout. The stricter screen requires tag agreement and a lag within −1 to 30 days. Neither screen holds speakers, subject matter or selection within programs fixed.

## Rebuild

Use the two URL indexes and two text archives in [Dataverse V2](https://doi.org/10.7910/DVN/Q2KIES) under their original names in `data/v2/`. Compare checksums with the deposit. Run from the repository root. Extract `fox-v3-code.tar.gz` and see `audit/README.md` for the original audit. To verify the download, run `shasum -a 256 -c SHA256SUMS.txt` in the download directory before rebuilding.

```sh
uv run python pipeline/baseline/release.py data/v2 data/audit
uv run python pipeline/baseline/index_text.py
uv run python pipeline/baseline/pile.py
uv run pipeline/baseline/export.py
uv run python pipeline/baseline/verify_pile.py
uv run python pipeline/baseline/text_quality.py
```

For program links and the caption supplement, put [Stanford videos.csv.gz](https://github.com/notnews/stanford_tv_news/blob/main/data/videos.csv.gz) in `data/audit/` and use the adjacent [archive_news_cc](https://github.com/notnews/archive_news_cc) checkout at commit `3fef071d150e87fedc9033e28618e155351e636d`. Live caption results can change.

```sh
uv run python pipeline/baseline/five.py data/v2 data/audit
uv run python pipeline/baseline/broadcasts.py
uv run python pipeline/baseline/shows.py
uv run python pipeline/baseline/dialogue.py
uv run python pipeline/baseline/panel.py
uv run python pipeline/baseline/mix.py
uv run --no-sync --with ../archive_news_cc python pipeline/baseline/captions.py
uv run --no-sync --with ../archive_news_cc python pipeline/baseline/show_sample.py
uv run python pipeline/baseline/caption_sources.py
uv run python pipeline/baseline/caption_quality.py
uv run python pipeline/baseline/caption_matches.py
uv run python pipeline/baseline/caption_summary.py
uv run python pipeline/baseline/copy_evidence.py
uv run python pipeline/baseline/validate_release.py
```

To rebuild `changes.csv`, put the [V3.0](https://doi.org/10.5281/zenodo.25396628) transcripts.parquet and additional.parquet in `data/v3.0/` and run `uv run python pipeline/baseline/changes.py`.

The build used archive pages collected December 18, 2026 (Pacific time). The raw caption pages are cached in `data/pile/archive/`. The SQLite database, candidates Parquet and sources CSV are intermediate files. Treat the outputs as restricted local derivatives. Original text remains in the historical deposit. The web tables retain trimmed notices in boundary fields.

## Rules and fields

The manifest (`manifest.csv.gz`) starts with all 112,148 source rows. Its unique key is (release, url). Match each URL to its vintage's text file using the indexed HTML filename stem. Preserve every status. Blank hash means no file. Empty text has the SHA-256 of empty bytes. A filename serving multiple URLs within a vintage is ambiguous and excluded. Among usable copies of a URL, prefer the refresh and fall back to the earlier release. This choice favors consistency and may miss improvements in the earlier copy. The exact original category, filename stem, hash and selection priority are available for checking that choice.

For each of the 46,722 usable URLs, the three web tables share a schema. Join to the manifest using release and url. Use the URL as recorded, usually a relative Fox path. All fields are strings except the date, word count, publication lag, overlap fraction and length flag.

- `title`, `published` and `tag` come from the index. The publication timestamp is retained as written. `show_tag` is the path component following shows or blank. It is a hint and can be wrong. `source_sha256` identifies original bytes.
- `text` contains the dialogue or supplementary page. `prefix` and `suffix` retain trimmed material after whitespace normalization. The cleaner handles the XHTML example and split speaker labels. It removes recognized notices and some promos. Stage directions, clips, commercial markers and some site text can remain. Untagged openings can be lost where the first recognizable speaker is used as the boundary.
- `notice` records Fox's wording (rush, partial, complete, full or unspecified). `air_date` is a date read from the opening notice, null when unrecognized. The parser accepts full and abbreviated English month names. Publication dates never fill this field. `publication_lag_days` subtracts the notice date from the calendar date printed in the publication timestamp. It is null if the notice date is missing. Review the 19 dialogue pages below −1 day and 222 above 30 days before assigning years. Source errors can persist. `words` counts whitespace-separated tokens and `long_page` indicates at least 5,000. This is a descriptive cutoff, not a completeness judgment.
- `kind` records the initial content class. All dialogue requires two apparent speaker labels, and at least 40 remaining words. The first label must occur within 650 characters unless there is a transcript notice, an explicit “may be updated.” ending within 400 characters and at least two distinct labels. Keep the speech before the first label in these late openings. On transcript paths, the parser also accepts a rush, rushed, partial or full transcript notice with “from” or “of” after a short lead-in. The field `evidence` distinguishes 22,399 pages with an explicit opening notice (`fox_notice`) and 104 interviews without one (`cavuto_interview`). The latter require the Your World interview tag, a transcript URL, opening Cavuto host credit, another apparent speaker in the first two labels, at least two more Cavuto turns, and a recognized footer. Restrict to fox_notice to exclude these interviews. These are conservative screening choices. They can miss monologues and unusual typography. Pages with suspect remaining notices or a removed suffix over 900 characters go to boundary_review, except for the verified author bio format containing “Story tips and ideas”.
- `decision` determines the file. Only dialogue enters transcripts. Rows labeled `recap` go to `recaps.parquet` (3,005,568 words, 2005–2018). They require the Cost of Freedom tag, a recognizable recap disclaimer, at least two distinct labels and 40 words. The disclaimer moves to prefix. The body retains topic headings. These edited summaries have evidence `fox_recap` and no assumed air date. In `additional.parquet`, commentary uses selected monologue tags, review covers unresolved transcript paths or short candidates, and other includes related reporting. These are triage groups. Boundary review, identical and overlap rows retain candidate text and boundaries. For raw data always use the referenced source bytes.
- `text_id` hashes text with whitespace collapsed. Among dialogue candidates equal hashes are retained once. Among pages with an extracted air date, process longer pages first. If at least 80% of a page's distinct eight-word sequences occur in another retained page that day, keep it separately with the matching `parent` URL and `fraction`. Matching ignores case and punctuation and uses ASCII letters and digits. A shared excerpt can be genuine. Missing dates, misdated broadcasts and lightly edited duplicates can escape detection.
- `coverage.csv` groups retained documents by publication year. Years without any positive pages are omitted. The 2025 index has no qualifying 2025 documents.
## Caption evidence

`captions.parquet` targets all weekday Stanford recordings of The Five starting at 5 p.m. Eastern, plus the 9 p.m. slot in 2017. There are 3,396 identifiers across 3,394 dates. Two dates each have both FOXNEWS and FOXNEWSW identifiers. The file covers recorded slots between July 2011 and August 19, 2024. It omits irregular start times. One recorded hour can contain ads or neighboring shows. Each row keeps identifier, Eastern date, raw snippet text, whitespace word count and an error if unavailable. Filter to positive words.

`show_sample.parquet` uses the same fields plus a `selection` list. For other mapped programs, choose the earliest same-day recording starting at or after 6 a.m. Eastern, breaking ties by identifier. Include tag conflicts and repetition flags (at least 10% internal repetition or a reported overlap). For agreement checks, take up to two dates per program-year by sorting the SHA-256 of the identifier. This sample intentionally emphasizes possible errors. It cannot estimate overall match rates.

`caption_dates.csv` lists every targeted recording and all possible inclusive web URLs by notice show and date, with a count and pipe-separated list. `caption_pairs.csv` has one row per candidate URL and nonempty caption identifier. `web_phrases` counts distinct five-word sequences after lowercasing and tokenizing on runs of ASCII letters and digits. `same_day` counts those also in the captions. `control` is the largest overlap among up to four nearest different dates with available captions of that program. `control_id` identifies the comparison recording. A missing control means no comparison date. Review ties and low overlaps even if the same date wins. Similar phrases can occur on adjacent days. A matching passage does not prove completeness.

### Caption checks

- `caption_sources.csv` records each archive page title, SHA-256 of decompressed HTML and number of snippet blocks. `title_agrees` checks station, show and local date against the identifier and Eastern date. `text_agrees` compares the released words with a second extraction from the HTML. The raw pages are cached locally. These hashes identify the originals if the live page changes.
- `caption_quality.csv` joins by identifier. Keep rows with no flags for a conservative sample. `common_share` measures the share of lowercase ASCII word runs in the fixed list of 20 common English words in pipeline/baseline/caption_quality.py. The screen flags empty results, shares below 15%, lengths outside 4,000–10,000 whitespace tokens and at least 10% repeated eight-word windows. `delete_chars` counts ASCII DEL control characters. These diagnostics do not clean the raw snippet text. A short or long recording can be genuine.
- `caption_summary.csv` aggregates pairs by notice show and tag comparison. Rows labeled all include the subgroups. A win requires strictly more matches than the best comparison date. The stricter count also requires matches for at least 10% of distinct web phrases. The median fraction uses all pairs for the group, including losses.
- `copy_evidence.csv` compares the same web text against captions for its own date and the other page's date for cross-page overlaps of at least 50%. Join on `url` to `text_quality.csv`. The other URL is `overlap_url`. Each side can have several recordings. A blank identifier and match count mean the sample has no usable caption for that side.

## Recording index

`recordings.parquet` contains 109,524 distinct Fox recording IDs from [Stanford](https://tvnews.stanford.edu/data). Each `identifier` is an Internet Archive item. Append it to https://archive.org/details/ or use it to join the [existing archive captions](https://doi.org/10.7910/DVN/OAJJHI). The 2023 collection file archive-cc-2023-all-nc.csv.gz includes original and processed caption fields. Check text quality before using them.

`show` is Stanford's label. `start_utc` comes from the recording ID. `date_eastern` and `time_eastern` use New York local time. `show_tag` is a conservative lookup defined in pipeline/baseline/broadcasts.py. Unmapped shows have a null tag. `candidate_urls` lists retained pages with a corresponding tag and notice date. For Your World, both Fox tags map to one program. The 22,448 recordings with candidates link to 15,876 distinct pages. These are possible matches. A rerun can match the same page more than once, tags sometimes disagree with the text, and empty lists can mean missing dates or unmapped names. Never count these links as independent transcripts.

## What was set aside

Of 46,722 distinct candidate URLs, 22,926 are in additional.parquet. There are 16,180 other pages, 5,539 tagged commentaries, 1,141 unresolved pages, 24 suspect boundaries, 23 overlapping pages and 19 identical copies. The manifest separately accounts for all missing, empty, ambiguous and superseded source rows. The automated screen is conservative and has no manually estimated error rate.


## Input hashes

SHA-256 checksums identify the exact four Dataverse files and Stanford index used in this build.

```text
ff64df81bb4ae4be7e94e8afff6904388661f4a5d9b55cbb4e782089a1422219  data/v2/fnc_transcripts_text_2025.tar.gz
a9f4880eb8c55bd225205488e51f1d5aff8f1dea729b1a2974b9152d38c03019  data/v2/foxnews-transcript-text.tar.gz
25f28d05fdf4457068170b8bb92528a99a1840213cc62133e9c7cd88f2b81a15  data/v2/foxnews-transcript-urls-2025.csv.gz
64d87fcb2b81cee682af2c6173793b75d5b7ed77af717a236eb939221db5cc54  data/v2/foxnews-transcript.csv.gz
90c4f34739b8f61217d1bf0e698e5a61306f0bf5e68375106ee9d468d94cffa8  data/audit/videos.csv.gz
```
