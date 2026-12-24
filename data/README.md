# Fox News dialogue, captions and recovery | 2003–2022

## Recovered texts

[Version 3.5](https://doi.org/10.5281/zenodo.25598030) preserves the six previous downloads. The new restricted research files include the reading collection, source captions, previous versions, the two original NewsBank word archives, correction records and the evidence for accepting or setting aside each program-date. Start with `EARLY-V3.5.md`. The frozen original review in `README-V3.5.md` precedes the additional early interviews.

1. Extract `fox-early.zip`. In `early/dates_with_early.csv`, each row represents a scheduled show and Eastern date. Sum `supported` for the combined count of 38,003, or `baseline_supported` for the first 37,400. The 8,741 remaining dates can include preemptions. [Program-year totals](https://github.com/notnews/tv_news/blob/87c07c403a6e97099e81ac4debf1e544a3fb22ae/coverage/fox_early.csv) include every year. Only the early-gap fields stop on July 1, 2009.
2. Join `early/selected_with_early.csv` by `show,date`. The 41,194 parts have unique `show,date,part` keys. Use `file` and `sha256` to select the text in the specified Parquet file. `early.parquet` is inside `early/`. The reading, in-slot caption and other-airing files are at the download root after assembly. Unselected candidates remain in the research files. Appending entire files can duplicate material.
3. Extract `fox-recovery.zip` for the earlier panel, caption quality, superseded assignments and decisions. The [page crosswalk](https://github.com/notnews/tv_news/blob/87c07c403a6e97099e81ac4debf1e544a3fb22ae/coverage/fox_early_pages.csv) shows early additions and preserves the printed date separately from the reviewed date. A `correct_year` entry needs strong text overlap. A `saturday_year` entry is provisional. Requiring strong agreement with the processed NewsBank words for every new date retains 447 of the 603 additions.
4. For early retrieval leads, `early/newsbank_targets.csv` identifies 1,524 remaining dates with NewsBank record numbers. The [first 101 dates](https://github.com/notnews/tv_news/blob/87c07c403a6e97099e81ac4debf1e544a3fb22ae/coverage/fox_early.md#what-remains-recoverable) each have at least one item with a reported length of 4,000 or more. These IDs have yet to be checked against a current subscription. The two original archives contain processed words. Neither the indexes nor the titles count as recovered transcripts.
5. `tv-followup.zip` addresses a separate set of 269 weekday-evening recording flags for CNN and Fox in 2022–2025. The 20 provisional late AC360 repeat links affect episode recovery only. `vanderbilt-checks.zip` documents missing dates, placeholders, title conflicts and checks against other shows.

Two downloads are split into numbered parts. From a fresh download directory, verify and join them before using `FILES-V3.5.sha256`. `EARLY-V3.5.sha256` checks the additional ZIP, guide and extracted early files.

```sh
shasum -a 256 -c PARTS-V3.5.sha256
cat fox_captions_extended.parquet.part0[1-5] > fox_captions_extended.parquet
cat fox-caption-sources.zip.part0[1-9] > fox-caption-sources.zip
shasum -a 256 -c FILES-V3.5.sha256
```

## Caption inventory

[Version 3.4](https://doi.org/10.5281/zenodo.25551634) adds `fox-inventory.zip` to the five V3.3 files. Extract it separately and work inside `inventory/`. Run `shasum -a 256 -c SHA256SUMS.txt` there to check its contents. Research access is restricted. The supplement provides metadata and comparisons. The downloadable text in `dialogue.parquet` comes from the Fox website. V3.4 excluded UCLA captions, Internet Archive captions and commercial transcripts. V3.5 adds recovery files separately.

Start with `broadcasts.csv`. Each row is one expected show and Eastern date. There are 30 shows. Preemptions can leave scheduled dates without a broadcast. To reproduce `with_text`, count each row once if any of `n_transcripts`, `slot_with_text` or `ucla_slot_text` is positive. These count website pages, Archive recording IDs and UCLA files respectively. A caption candidate must match the program, date and scheduled start hour. A blank slot count means the hour could not be tested. Excerpts and partial captions qualify. An incorrect recording label can also pass.

| Caption sources within date range | Dates inclusive | Expected | With candidate text | Missing |
|---|---|---:|---:|---:|
| Neither | 2003-01-01 to 2006-09-28 | 8,146 | 2,515 | 5,631 |
| UCLA | 2006-09-29 to 2009-07-01 | 5,911 | 4,316 | 1,595 |
| Both | 2009-07-02 to 2012-02-29 | 5,892 | 5,630 | 262 |
| Internet Archive | 2012-03-01 to 2022-12-31 | 26,795 | 18,008 | 8,787 |
| **Total** | | **46,744** | **30,469** | **16,275** |

The website contributes 22,870 dates, Archive extracts add 5,540 and UCLA adds another 2,059 in that order. Each source window uses the limits of this collection. The sources cover different programs and years. The saved Archive extracts are selective, especially after 2014. Changes in this table cannot establish changes in Fox publishing behavior.

* `gaps.csv` assigns one review category to each missing date. `retrieval.csv` lists 7,995 recording IDs for 7,980 dates without observations in the saved extracts. Their caption availability remains unknown. The 5,631 dates before either caption collection still count in the denominator.
* Join `recordings.csv` to `observations.csv` by `identifier`. This expanded recording inventory is separate from the older file of the same name inside `metadata.zip`. Multiple extracts and text versions can describe one ID. Use `https://archive.org/details/<identifier>` to investigate. Stanford and Archive can index the same recording.
* `ucla_recordings.csv` uses a release-specific `ucla_row`. Of 14,531 files, 14,010 have at least one nonblank cue. Check clock agreement, nonempty cues and decoding errors. `lacc.csv` contains historical counts from a separate processed export. Do not add those counts to the original files.
* `caption_pairs.csv` compares distinct five-word phrases for 3,746 Archive versions across 3,175 dates. Join on `identifier` and `sha256` for the Archive version, and `ucla_row` for UCLA. `prior_ucla_row` refers to the same show seven days earlier when available. `caption_pairs_2011.csv` repeats the 2011 subset with ordered word matches. On June 8, 2011, Special Report shared only 1,262 of 7,016 UCLA phrases, yet 5,155 words matched in order. Inspect weak matches before dropping them. Both sources can contain errors.
* Join `transcription_metadata.csv` to the website `pages.csv` by `text_id`. Credits and editing flags use text patterns and can miss variants. `program_aliases.csv` and `schedule_changes.csv` document title mappings and schedule exceptions. `inputs.csv` identifies build inputs by path and hash, including private inputs.

See the [collection and matching methods](https://github.com/notnews/fox_news_transcripts/blob/main/data/scripts.md#caption-inventory) and the [source guide](https://github.com/notnews/fox_news_transcripts#which-fox-news-data-should-i-use). The separate Special Report commercial references in `fox-audit.zip` do not count toward this text inventory.

## Website files

[Version 3.2](https://doi.org/10.5281/zenodo.25470631) contains 25,568 distinct dated pages and 94,990,418 whitespace-delimited words. A page might contain one interview, a segment or a longer broadcast. For analysis start with dialogue.parquet and join pages.csv on text_id. For coverage start with coverage.csv. The historical collection and the recording indexes are incomplete. Files are restricted to research use. Run `shasum -a 256 -c SHA256SUMS.txt` alongside the downloads before extracting the ZIPs.

[Version 3.1](https://doi.org/10.5281/zenodo.25403767) included web publications through 2024. Version 3.2 uses broadcast dates through 2022, incorporates additional recovered pages and changes the table structure. Use the earlier release to replicate results based on its sample.

## Transcript coverage

**22,870 of 46,744 expected show-dates have at least one transcript (48.93%).** The remaining 23,874 have none in this collection. The denominator includes all regular dates for the 30 programs in calendar.csv, generated from periods.csv before matching transcripts. It includes dates without a recording. A scheduled program may have been preempted.

Count each show on each expected date once, even if Fox published several excerpts. The 109 pages outside the regular schedule remain in the text collection and contribute to neither side of the coverage calculation.

In year.csv, month.csv, show_year.csv and show_month.csv, divide `represented_dates` by `regular_dates`. When combining rows within one file, sum each column before dividing. Leave coverage undefined for a zero denominator.

## A short guide

* **What can I read?** dialogue.parquet has one row per page. pages.csv contains the same identifiers and metadata without the body.
* **What is missing?** calendar.csv is the expected schedule. coverage.csv retains every regular show-date and adds page totals. The unique key is show and date. A blank indicates missing or inapplicable evidence. Zero pages means none in this collection.
* **How does this change over time?** year.csv, month.csv, show_year.csv and show_month.csv give totals and show breakdowns. Use one file at a time. A page outside regular hours can still be counted by air date.
* **How much is transcribed?** Read the notice and extent fields together. A rush notice cannot establish completeness. Caption overlap estimates how widely matching language occurs across the recording. No part of this archive certifies full episodes.

## Schedule and recording evidence

Dates are ISO calendar dates, hours are US Eastern, counts are nonnegative integers and flags use 1 for yes and 0 for no. Identifiers and masks are strings. Import blocks as text to retain leading zeroes.

**periods.csv** lists inclusive start and end dates within the study window for each show. Join on show and period_start = start. days uses wd for Monday to Friday, tue_sat for Tuesday to Saturday, sat or sun for one weekend day, weekend for both, and daily for all days. hours_et and expected_hours_et are two-digit start hours, with a pipe between alternatives. Blank means no hour test. source and support are historical references. evidence distinguishes a documented rule from a proxy. Both assume some schedule continuity and can include holidays and preemptions.

**calendar.csv** has 46,744 regular opportunities across 30 shows before matching any website pages. recorded_any_hour includes overnight starts. recorded_in_slot requires a matching show label and expected start hour, and is blank for undefined hours. slot_evidence distinguishes same_show, other_label, no_start, no_stanford_day and no_hour. Other labels could be specials or errors. A program already in progress can produce no start. No Stanford day means the index has no entries that day. The main calculation does not use Vanderbilt.

**recordings.csv** preserves 96,652 recording IDs. Join show and date to calendar to inspect the component recordings. Aggregate before joining to individual pages to avoid multiplying rows. Each identifier follows https://archive.org/details/ and determines one recording. label is the source title. show is the standardized program when mapped. time_et is the local start time. stanford and cc_export flag the Stanford inventory and selected four-program caption extracts. cc_words counts available words in those extracts only. Blank means unchecked and zero means empty. The inventories share Internet Archive material. One ID in both counts once. A repeat on a later local date can appear twice under different IDs.

**exceptions.csv** retains mapped dates with off_day or outside_window status and pipe-separated identifiers. **fox_report_check.csv** is a separate sensitivity check. Vanderbilt's printed FNC Evening News dates contribute vanderbilt_segments when a majority of starts fall in the printed 6 p.m. hour. Compare by date only. Zero means no accepted entry. The timing rule is a proxy for Fox Report. In 2010–2013 the 1,399 regular dates split into 1,039 with both Vanderbilt and the expected recording slot, 316 slot only, 42 Vanderbilt only and two neither. Removing this historical timing proxy leaves the website and inventory totals unchanged.

### What Vanderbilt adds

The [date-level check](https://github.com/notnews/tv_news/blob/97aef78cef8a67c553bd691114041234faf16e56/coverage/vanderbilt_historical_check.csv) reproduces all 1,399 dates. Only 11 of the 1,081 accepted dates have a description beyond a placeholder. On the 42 dates with only the Vanderbilt signal, 477 segment rows have empty abstracts, eight have preliminary notices and one has an availability notice. A notice may explicitly say a recording exists. It supplies no dialogue.

The [wider recovery study](https://github.com/notnews/tv_news/blob/97aef78cef8a67c553bd691114041234faf16e56/coverage/fox_recovery.md) found UCLA captions for all 30 weekdays in that group and [an earlier broadcast](https://archive.org/details/FOXNEWSW_20121230_230000_FOX_Report) for December 30, 2012. The 11 unresolved dates are all weekends in 2010. That year's UCLA inventory has 261 weekday starts and zero weekend starts at 7 p.m. Eastern. The Archive inventory has 93 of 104 weekend starts at that hour. This pattern helps explain why the remaining gaps cluster on weekends.

A recording title alone can mislead. On June 20, 2010 the [3 a.m. file labeled FOX Report](https://archive.org/details/FOXNEWS_20100620_070000_FOX_Report) opens with a story about a death sentence. Just two of its 5,283 distinct five-word sequences occur in the [previous evening’s Fox Report](https://archive.org/details/FOXNEWS_20100619_230000_FOX_Report). There is no basis here to credit the Sunday evening program or link this file as a repeat.

The [Vanderbilt source review](https://github.com/notnews/tv_news/blob/97aef78cef8a67c553bd691114041234faf16e56/coverage/vanderbilt.md) separately checks recent excerpts against dialogue. Three caption attributions in 2022 rely on that evidence. Excluding those matches reduces the initial recovery count from 37,400 to 37,397 and the V3.5 count from 38,003 to 38,000. The schedule stays fixed. Neither a missing calendar entry nor a missing abstract establishes that a show failed to air.

## Texts and provenance

**dialogue.parquet and pages.csv** use unique Fox-relative url and text_id (SHA-256 of the whitespace-normalized text). text is supplied only in Parquet. show is the resolved program. air_date is the printed date and published is the website date. publication_lag_days is their difference. date_basis is within_30_days or delayed_caption. The latter 371 pages met the historical date check against 6 p.m. captions and nearby dates. The ordinary 30-day filter alone loses those pages. input names the intermediate source file. origin identifies the V3.1 subset, caption restorations, sitemap scans, ordinary story search, Wayback recovery, additional interviews, reviewed Kelly additions or delayed postings. words counts whitespace-separated tokens.

schedule_status is regular, off_day or outside_window. Pages outside the regular calendar remain in the text file and summaries. recorded_in_slot on a page is a date-level match, with blank for no applicable test. The archive never equates a page with a unique airing. notice_opening gives up to 230 whitespace-normalized characters. notice_label records rush, partial, excerpt, full, complete or unspecified. explicit_excerpt identifies partial or excerpt. mentions_editing flags the word edited. A full interview can occupy only part of a program.

**Extent estimates** are exploratory. has_program_opening and has_program_closing flag stock phrases within the first and last 700 characters. transition_cues counts returns and break announcements. Review the patterns in fox_news_transcripts/extent.py. extent and extent_evidence use the first applicable rule below.

1. An interview mention in the notice before a click prompt gives interview. This recognizes few interviews. An explicit excerpt otherwise gives segment.
2. A supported caption share of 40% or less gives segment.
3. At least 80%, matched first and last blocks, at least 4,000 caption words and both boundary cues give substantially_complete.
4. At least 50% and two transition cues give multiple_segments. This can include entire episodes.
5. Otherwise the result is unknown. Neither missing evidence nor a short page alone establishes an excerpt.

## Caption comparisons

**caption_pages.csv** records attempted comparisons by text_id. **caption_dates.csv** combines the distinct phrases of supported pages for one show and air_date before rescoring. Its scope is date and text_id is blank. Unmatched pages cannot contribute to the combined measure. It may underestimate coverage. Never sum the page shares.

Use identifier and control_id to inspect the recording and the previous usable date of the same show within 60 days. source identifies the local caption file. Program and hour must agree with the schedule. Within a date use the earliest eligible start with nonempty text and break ties by identifier. Caption sources in order are The Five, the multi-show sample, the 2014 network export and then selected historical extracts. Reject short, highly repetitive or severely garbled caption text. These comparisons use a wider text pool than cc_export.

caption_words counts whitespace tokens. Split lowercase alphanumeric caption tokens into 20 equal-sized blocks by word position. page_phrases counts distinct five-word sequences. shared and other_shared count distinct matching sequences on the target and comparison recordings, excluding phrases across block boundaries. A match requires at least 100 shared phrases and 20% of page phrases. match or caption_match is ambiguous if the control meets that bar, supported if only the target does, weak if neither does and unchecked when no comparison is available. blocks marks a block if at least 10 distinct phrases and at least 10% of its phrases match. caption_coverage is the fraction of marked blocks for supported matches, from 0 to 1. This is not a fraction of minutes or a verbatim word alignment.

Coverage is selective. The early explicit excerpt notices and the measured caption sample have no overlapping pages here. The heuristic categories lack independent accuracy estimates. The Five on September 3 and 4, 2013 matched 3 and 20 blocks respectively. Inspect the masks before interpreting changes in style or length.

## Counts and rebuilding

**coverage.csv** adds n_transcripts, words, explicit_excerpts and the date-level caption_coverage to regular opportunities. Four Fox News Sunday interviews on September 25, 2005 count as one represented date and 3,393 words.

In the four summaries, show is the program or all. year is YYYY and month is YYYY-MM. regular_dates equals represented_dates plus zero_page_dates. recorded_in_slot counts dates with an expected recording and represented_in_slot counts those that also have a page. Both describe recording evidence. n_transcripts, words, mean_words and median_words cover all dated pages, including outside_regular. Mean and median are blank for zero pages. explicit_excerpts, delayed_caption and measured_pages count flags or nonmissing caption measures. The last five columns count the mutually exclusive extent estimates. Early recording gaps and the sharp fall in web coverage in 2022 limit comparisons.

Run `python summarize.py .` from the extracted metadata directory to reproduce the four summaries. With PyArrow installed and dialogue.parquet alongside them, run `python validate.py .` to check IDs, words, dates, recording references and denominators. For an offline rebuild of classifications, calendar, coverage and summaries, follow README.md in scripts.zip. The rebuild uses supplied recording references and caption comparisons. The website rebuild uses no raw captures, captions or collection history. V3.5 distributes the recovery materials separately.
