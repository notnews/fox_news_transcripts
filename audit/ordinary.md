# Fox stories with ordinary titles

## What this pass can establish

A URL can lack a transcript label and still contain a dated broadcast. For example, the [December 28, 2007 Special Report panel](https://www.foxnews.com/story/special-report-panel-on-benazir-bhuttos-assassination-race-for-iowa) has a rush transcript notice. Fox published the page December 31. It supplies 1,991 words including the opening clip. The notice identifies the broadcast. The text covers a segment.

The historical [sitemap inventory](recovery.md) has 214,635 distinct story paths remaining after excluding transcript-prefixed titles, known slugs and two hand-picked controls. This base is selective. It misses pages outside the 66 sitemap files, changed aliases and pages Fox no longer lists. A known slug might be unrelated to the original page.

- The random comparison uses the first 300 paths in ascending SHA-256 order. This fixed sample is independent of the targeted rules. It includes two retained pages, one also captured by each targeted rule.
- The initial search selected 906 paths with a show or host term.
- The follow-up selected 426 paths after the sample revealed Glenn Beck. It also uses panel, interview and other host terms. It is exploratory. See the exact expressions in [story_frame.py](../pipeline/recovery/story_frame.py).

These groups overlap. Use the union of 1,616 paths for total counts. The second search was informed by the sample, so the two groups are unsuitable for estimating out-of-sample accuracy. Do not generalize retrieval yield to the entire network.

## Reproduction and provenance

Run the previous [recovery pipeline](recovery.md#full-candidate-pass), then `make fetch-stories` for the network pass and `make stories` for offline extraction and checks. This writes to `data/audit/recovery/ordinary/` and shares the hashed HTML checkpoints under `data/audit/recovery/raw/`. The first collection used three workers and a separate follow-up worker. After a burst of HTTP 406 responses the fetcher was changed to resume serially and stop on access or rate-limit errors. Earlier attempt times and statuses are retained when a checkpoint is retried. The site might not return the same content later. Retain these files under the same access restrictions as the archive.

| File | Unit and interpretation |
|---|---|
| frame.csv, yield.csv | Candidate path and group counts. Group totals overlap. |
| sources.parquet | One retrieval result per candidate, including the site paragraphs, canonical address, status, timestamp and content hash. |
| classified.parquet, decisions.csv | Proposed text and decision for every path. Inspect rejected material here, including monologues and possible recorded clips. |
| candidates.csv, pairs.csv, passages.csv | [Duplicate evidence](duplicates.md) within this batch and against all V3.1 inclusive pages and the 380 earlier recoveries. |
| recovered.parquet, show_dates.csv | Additional texts and their distinct show dates against the original coverage baseline. |
| analysis.parquet, publication_month.csv | Combined local analysis table and publication-month counts, words and means by show and source. Sum counts and words before calculating pooled means. |
| coverage.csv | All original show dates, including zeroes, using the [0–30 day rule](selection.md). The first contributing source gets credit once, in order of release, caption restorations, sitemap recovery and ordinary stories. |
| speaker_evidence.csv, speaker_year.csv | Label diagnostics by URL and publication year. No pages were removed on the basis of these diagnostics. |
| analysis.json, manifest.json, checksums.csv | Source and output counts and SHA-256 hashes. |

The classifier uses explicit notices, speaker turns and the original [recovery checks](recovery.md). It handles broken rights footers such as “C ontent” and bare dates such as April 10 2008. For Glenn Beck, it looks for a label other than Beck, host or crowd outside marked audio and video clips. The `host_or_clips` decision flags uncertain cases. These pages can be transcripts even if there is insufficient evidence of an exchange. The test does not establish whether the rest of the text is a monologue.

## Reading speaker evidence

Compare the last name-like tokens from adjacent speaker labels. Count changes both across the text and outside explicit clip or videotape markers. This treats a full name and a surname as possible variants of the same speaker. It can conflate people with the same surname and misread titles. Generic labels such as audience member are counted separately. Unbalanced recording markers make inside versus outside counts uncertain.

An interview introduced as a videotape can supply all the exchanges on a page. For example, [Van Susteren's Limbaugh interview](https://www.foxnews.com/transcript/exclusive-rush-unleashed-parts-1-and-2) uses that format. Restricting to pages with live name changes would disproportionately remove some shows. These diagnostics cannot identify speakers or establish that a recording was live.

## Retrying failures

Run `make fetch-stories` to resume Fox first. It skips completed pages and recorded 404s. Then `make fetch-wayback` checks live 404 and 410 paths from both recovery frames with the [Internet Archive availability service](https://archive.org/help/wayback_api.php). It accepts only the requested Fox path with a successful snapshot status and checks the capture timestamp. One worker uses [EDGI’s WaybackSession](https://wayback.readthedocs.io/en/stable/usage.html). It spaces availability queries at least five seconds apart and saves all lookup results before requesting any pages. Replay requests start at least 35 seconds apart within a run. HTTP 429 stops the pass and saves a pause of at least 30 minutes, longer if requested by the server. The worker also stops before the next request if fewer than 512 MiB are free on the cache volume. After the pause, rerun `make fetch-wayback` to resume from the checkpoints in `ordinary/wayback`. A listed snapshot alone never contributes text. The saved Fox status remains unchanged.

Run `make stories` to analyze the local responses offline. `sources.parquet` retains the 1,616 ordinary-title Fox responses. `replays.parquet` holds the additional verified replay responses with archive URLs and content hashes. The archived page still needs a matching Fox canonical URL, program, full broadcast date, speaker evidence, plausible publication lag and duplicate checks. For older pages lacking the time element's datetime attribute, the parser reads the printed publication date from the time element. It never substitutes a capture or modification date. For example, the Jack Reed page has a 2007 notice and prints a 2015 publication date. It stays in date review.

The ordinary-title decision file also covers successful replays of missing first-pass sitemap pages. The `retrieval` field distinguishes Wayback from Fox. `retrieval.csv` combines the two disjoint discovery frames and preserves initial and final live statuses, attempt counts, replay links and decisions. `yield.csv` remains restricted to ordinary titles. Its HTTP measures refer to live Fox. Its retained counts include successful archive additions for those paths. The combined analysis table labels archive additions `wayback`. Coverage credits a date to Wayback only if none of the earlier sources already supplied a qualifying page.

## Coverage download

`coverage.zip` bundles the show-date and monthly tables, yield, publication-month counts, the two original frames, unmapped recording labels and the three method notes. It contains no transcript bodies. Use `coverage_month.csv` for broadcast dates and `publication_month.csv` for web publication dates. The former only counts eligible pages matched to the frame. The latter includes all retained pages. A new excerpt for an already represented date changes the transcript count but leaves the number of represented dates unchanged.

## Initial December 19, 2026 snapshot, before retry

Of 1,616 distinct requests, 707 yielded article bodies, 15 returned HTTP 404 and 894 returned HTTP 406. A serial retry still encountered 406. The archive.org availability endpoint listed seven snapshots in a ten-path Special Report probe, but web.archive.org did not serve the replay requests from this environment. No snapshot was counted as text. The failed web pages remain unknown. In particular, the follow-up is substantially incomplete.

There were 286 eligible candidate texts. The Hannity and Karl Rove page matched a V3.1 text and the Colin Powell page matched an earlier sitemap recovery. The remaining 284 pages supplied 635,470 words. Of their 278 distinct show dates, 246 were new in the defined frames, 31 outside the frames and one previously represented. The complete local table has 23,140 rows. The 369 newly represented dates since V3.1 include the nine caption restorations and 114 from the first sitemap pass. These coverage figures cannot establish episode completeness.

The largest addition is 239 Special Report texts. In the six-program proxy, 89 weekday dates in 2008 and 97 in 2009 acquired a Special Report text. Both years started at zero. Because the collection rule selected program names and many pages could not be read, this is evidence of gaps in prior discovery, not a representative sample of Fox broadcasts.

## First December 19 retry results

The serial pass resolved all 894 earlier HTTP 406 responses. Fox returned 878 successful responses, including one empty article body, and 16 HTTP 404s. Of those 894 URLs, 513 met the retention rules. The separate replay pass saved 22 archived pages from the earlier sitemap frame and retained ten. Five had substantial overlap, four lacked program evidence, two had questionable dates and one fell outside the date range. The archive returned no listed capture for seven lookups and stopped serving replays with HTTP 429 on the next unresolved request. Of 126 total live 404s across both frames, 96 had no archive lookup in this run. The replay pass remains incomplete.

Two previously retained Special Report texts were set aside after newly collected near copies showed conflicting dates. The dates are October 22–23, 2007 and February 11–12, 2008. Neither pair has independent caption adjudication in the Stanford frame. The local analysis table therefore gained 521 net texts and 359 net represented show dates. It contains 23,661 texts and 89,464,231 words. Of the 44,804 show dates across the two separate frames, 19,886 are represented. Do not use the pooled ratio to estimate network completeness. The roster and measurement change in 2010.

The earlier snapshot's 284 ordinary additions are superseded by 795 ordinary additions and ten Wayback recoveries. The 2003 publication-year count is now 398, up from 358 in V3.1. The earlier and later publication dates are taken from Fox, never the date of the crawl.

## Completed December 19 Wayback pass

The availability service listed a matching capture for 99 of the 126 live 404s. All 99 were saved. It listed none for 20 sitemap and seven ordinary-title URLs. This only checks the service’s closest result for each requested URL. Other versions or URLs may exist.

Of the 77 additional pages, 25 contributed 51,391 words. The remaining 52 included 31 without a qualifying program notice, ten flagged for overlap, six outside the period, four with uncertain dates and one flagged for quality. A missing notice can exclude real dialogue. For example, the Howard Wolfson interview opens with Chris Wallace speaking on Fox News Sunday but lacks a verified air date. The February 9, 2005 Karl Rove interview overlaps an existing version under a different URL.

The updated local table contains 23,686 texts and 89,515,622 words, including 35 Wayback texts across both passes. The 16 newly represented dates comprise seven Hannity & Colmes, six Fox News Sunday, two Special Report and one Hannity. All are in the schedule-based frame. The recorded frame did not gain dates.

For 2003, 399 texts have a Fox publication date in the year. The air-date table has text for 285 of 1,357 expected show dates (21.0%). One newly represented date is November 2, when Fox News Sunday interviewed Donald Rumsfeld. The schedule approximates possible airings for selected shows. Preemptions can inflate the denominator and a partial excerpt can count toward the numerator.
