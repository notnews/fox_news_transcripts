# How articles entered the Fox text archive

The original files still distinguish URLs and Fox categories. The error is treating membership in the text tarball as evidence of a broadcast transcript. The pre-V3 legacy converter made that assumption explicit. It was written after the deposit.

## Follow one article through the 2025 run

1. The [discovery notebook](https://github.com/notnews/fox_news_transcripts/blob/1dbb84c3aad23de9d53de4816e5df2b8a84ded06/scripts/01_get_transcript_urls.ipynb) used the transcript category as a starting list of tags. It displayed rows whose category name differed from TRANSCRIPT but never used that display to filter. It searched every category path containing `shows`, appended every tag result, and kept the first occurrence of each URL. It did not require membership in the original category. The 10,000 initial results were not independently unioned into the export.
2. Even a tag ending in `/transcript` returned mixed pages. The [March 17 log](https://github.com/notnews/fox_news_transcripts/blob/1dbb84c3aad23de9d53de4816e5df2b8a84ded06/scripts/fox_news_transcript_scraper.log) reports 317 + 174 + 171 + 121 + 189 = 972 items before the sixth query, `fox-news/shows/ingraham-angle/transcript`, then 1,614 from that query. The next query was Hannity. The deposited order agrees with all five preceding boundaries and jumps from 2017 to 2025 exactly at the expected Hannity boundary. The inferred Ingraham block (one-based data rows 973–2,586) has 789 transcript paths, 545 media, 203 video, 68 opinion, eight politics and one shows. Its 2023 rows are 159 media and 124 video. These are reconstructed blocks because the export did not retain the query alongside each row. Later blocks cannot generally be inferred by adding counts after URL deduplication.
3. Data row 1,195 is [Laura: Biden is spiraling downward](https://www.foxnews.com/media/laura-biden-is-spiraling-downward). Its path is `/media/` and its original category is `Fox News Flash`. Its saved first paragraph begins “Fox News host Laura Ingraham reflects on President Biden’s failures”. The [downloader](https://github.com/notnews/fox_news_transcripts/blob/c2e3e3a22af47f822932adf17ca3920d58d553f4/scripts/02_download_transcripts.py#L141-L202) saved HTTP 200 responses without checking page type.
4. The [text notebook](https://github.com/notnews/fox_news_transcripts/blob/1dbb84c3aad23de9d53de4816e5df2b8a84ded06/scripts/03_transcript_to_text.ipynb) opened every gzipped HTML file, found the first `p.speakable`, then collected its text and that of its following siblings. This marker occurs on both articles and transcripts. With no marker the notebook wrote an empty file. With a marker it wrote text regardless of the URL, category, speaker labels or transcript notice. It archived the whole directory.
5. Replaying the rule on the seven retained nonempty examples reproduced all seven deposited SHA-256 hashes, including the 320-word article and 9,082-word Five page. The article's digest is `1e429b339aa52a721560c7c856a7d7938410b5e3f5538767e45e9cfab7f20ba3`. The two outputs have the same file format. A reader opening only the text tarball sees no category column.
6. The later [legacy converter](https://github.com/notnews/fox_news_transcripts/blob/d78dcb5/src/fox_news_transcripts/convert.py#L110) assigned every non-video URL the kind transcript. The [current live scraper](../src/fox_news_transcripts/scrape.py#L121) separately filters URL paths. Neither explains how the 2025 files were collected.

## Why the mix changed

| Recorded step | 2022 | March 2025 |
|---|---:|---:|
| Initial category results | 1,890 | 10,000 |
| Show tags queried | 33 | 61 |
| Results before deduplication | 32,263 | 117,080 |
| Unique URLs | 24,530 | 87,618 |
| Broad Hannity tag results | 5,494 | 9,990 |
| Hannity transcript tag results | 1,135 | 1,761 |

The [2022 discovery](https://github.com/notnews/fox_news_transcripts/blob/758030713d15d13edeeaca2c7400c55964b01ca3/01_get_transcript_urls.ipynb), [download](https://github.com/notnews/fox_news_transcripts/blob/758030713d15d13edeeaca2c7400c55964b01ca3/02_download_transcripts.ipynb) and [parsing](https://github.com/notnews/fox_news_transcripts/blob/758030713d15d13edeeaca2c7400c55964b01ca3/03_transcript_to_text.ipynb) notebooks show the same basic strategy. The earlier index already included 5,026 media URLs. In 2025 the scraper queried all 33 prior tags plus 28 more, including O'Reilly interviews, Talking Points, On the Record interviews, Fox & Friends recipes and the generic shows tag. The first three correspond to 501 newly included 2016 pages. The seed page size changed from 30 to 10. The evidence does not isolate the effect of that change from changes in Fox's index.

The broad Hannity query returned 30 items at offset 9,960 and zero at 9,990. Three other queries stopped at exactly 9,990. None of the 202 broad-category 2016 Hannity URLs survived, while the 16 tagged Hannity/transcript survived. A result ceiling that pushes out older pages is a strong explanation. Historical per-page responses are missing, so changed tagging or removals remain possible. No downloader retry can recover a URL absent from its input.

A separate timeout occurred on Tucker Carlson Tonight. The retry loop broke but the code then reused the last response, logging another 30 items immediately after the timeout and advancing the offset. The log cannot identify the skipped URLs. This event does not explain the Hannity losses.

## Two other discrepancies resolved

- Both missing text files with substantial dialogue failed strict UTF-8 decoding. The notebook printed byte offsets 123140 for Dershowitz and 352386 for Watters. Both errors recur at exactly those offsets on the archived HTML. The run visited 87,403 files and wrote 87,401 text files. Three shared filenames explain why 87,401 files can join to 87,404 URL rows including empty files. Preserve the raw bytes and record decoding failures separately from empty pages.
- The historical year table came from a separate uncompressed CSV read in the parsing notebook. Its saved output sums to 54,382, while the discovery notebook wrote 87,618 rows to the gzipped CSV. The year table counted URLs without checking for usable text. The uncompressed input's provenance remains unresolved.

## Minimal correction

Keep the original files for replication. Publish one companion manifest with one row per URL and vintage. Separate the URL path, Fox category, extraction status and reviewed content type. Offer filtered views from that manifest. A page with both reporting and quotations can be marked as an article with an excerpt. Avoid filtering on category name alone. Only 24 of 1,444 positive 2016 transcript paths have category name “transcript” ignoring case, compared with 1,215 of 1,890 in 2018. Preserve every query-to-URL association before deduplication in future runs, page by date when supported, and compare the resulting index with both previous releases before downloading.

The notebooks and log were recovered by following the pre-pruning reference in commit 9b79cd4. The current local historical tree omits them. Saved notebook state includes out-of-order executions and inconsistent variable names, so the reconstruction uses saved outputs, the dated log, the deposited order and replay on saved HTML. It does not assume that running every cell in sequence would reproduce the server's historical responses.
