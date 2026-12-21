# Fox website dialogue and recording coverage, 2003–2024

Use the local outputs under `data/audit/broadcast/shows/scan/`. These extend the published release. The [calendar](report.md) uses 30 show families. Its 2024 recording window ends August 20. Program selection, changing slots, reruns and holidays prevent interpreting its total as a census of Fox.

## What changed

[Fox introduced The First 100 Days](https://www.foxnews.com/entertainment/martha-maccallum-premiering-new-primetime-show-the-first-100-days) on January 16, 2017. [The Story took the 7 p.m. slot on May 1](https://press.foxnews.com/2017/04/bill-oreilly-to-depart-fox-news-channel). The parser now requires an explicit program notice and recognizes three title variants. The 68 qualifying pages represent 68 of 75 weekdays. Stanford lists 72 dates at that hour and 65 have pages. For February 20–22 it labels that hour Tucker Carlson Tonight. Preserve the disagreement.

`history.csv` places counts and mean words from the original refresh by publication year alongside regular calendar dates by air year. The refresh columns come from `data/audit/annual.csv`. Positive means nonempty and transcript_positive counts nonempty pages under the `/transcript/` path. Neither is the cleaned dialogue count. The page mix changed radically. In 2023 the refresh had 2,157 nonempty pages, 27 of them transcript pages. Its means were 773 words overall and 9,515 for transcript pages. The stricter join keeps 22 regular dates, all Fox News Sunday. That show has no designated cable start hour here. Consequently zero slot matches is compatible with some Sunday transcripts. A blank percentage means no recorded denominator.

`history_month.csv` and the calendar summaries use pages meeting the 0–30 day rule. `changes.csv` compares adjacent years for the same program, exact scheduled hour and calendar months with recordings in both years. It omits multi-hour proxies and August 2024. Require at least ten recorded dates in each comparison and ten pages per side for a length ratio. The comparison uses the observed number of dates within each month. Changes are descriptive, without a significance test.

## What changed within programs

`length_windows.csv` compares 20 matched pages before and after eligible dates for a show and hour. The 40 pages must span at most 120 days. `length_switches.csv` retains complete changes across 6,000 words. This exploratory threshold highlights switches between short and long pages. It does not certify episode completeness. These overlapping windows are dependent.

| First long page | Show | Prior median words | Later median words |
|---|---|---:|---:|
| 2013-09-04 | The Five | 1,256 | 8,022 |
| 2015-06-03 | Hannity | 1,341 | 7,798.5 |
| 2015-06-03 | The Kelly File | 1,683 | 7,738 |

The [June 2 Hannity page](https://www.foxnews.com/transcript/giuliani-on-why-america-is-not-respected-on-the-world-stage) ends when Giuliani thanks the host. The [June 3 page](https://www.foxnews.com/transcript/reporter-who-broke-boston-terror-probe-story-speaks-out-on-hannity) starts with a preview and ends with the host saying goodbye. The Kelly File moved from [an exchange with guests](https://www.foxnews.com/transcript/should-police-chief-be-fired-for-releasing-josh-duggars-juvenile-record) to [a longer page with a signoff](https://www.foxnews.com/transcript/exclusive-the-duggars-open-up-about-molestation-allegations-on-the-kelly-file). A shared date suggests a change in publishing or collection. It cannot distinguish those mechanisms.

For The Five, `switch_captions.csv` links to the existing V3.1 [caption comparison](validity.md). The median recording changed from 7,251 to 7,411.5 words. Median distinct five-word phrases shared by page and same-day captions rose from 704 to 4,336.5, compared with 3.5 and 26 for other dates. That supports a change in the share of the broadcast represented online. No linguistic outcome was estimated.

## Date checks and local files

Run `make history` after the sitemap build and caption extraction. The extra input is built once with `python -m pipeline.coverage.cc_extract 2014 --fox` from the split Dataverse export described in [the calendar audit](report.md). The file labeled 2014 contains earlier years. This file is used for a separate text check. The original calendar denominators remain frozen for this test.

`date_evidence.csv` preserves every date-review decision. The three bulk posting dates are April 5, April 19 and May 31, 2012. The embedded video upload date is converted to Eastern time. Copyright years can support a year but cannot verify a day. For Special Report compare exact, distinct five-word phrases against all Fox recordings starting in the 6 p.m. Eastern hour on the printed date, one day either way and one week either way. Require at least 100 shared phrases covering at least 20% of the page's phrases, an available comparison date and no comparison reaching that threshold. Exclude weekend dates and known overlaps. Preserve all printed dates. Differences in captioning, clip reuse, omissions and mislabeled recordings remain possible.

`dated_dialogue.parquet` combines pages eligible for the 30-day rule with caption-supported delayed pages. Filter date_basis to within_30_days to reproduce the stricter sample. Having a dated page does not guarantee a calendar match. `date_sensitivity.csv` shows both counts on the same calendar keys. `grapevine_pages.parquet` preserves raw material whose first line mentions Grapevine. It has no verified broadcast dates or duplicate screen. Other unresolved pages remain in `unassigned.csv` with their openings. The audit ZIP contains metadata, code excerpts and checksums. The ZIP contains short opening excerpts and is for local review. Full texts stay local.

## Reading the revised tables

Start with `dated_year.csv` and `dated_month.csv`. Filter show to all for totals or select a named program. Never sum totals and shows together. The first columns count every dated page by printed air date, including days outside the regular calendar. The remaining columns count regular opportunities and matches. The two pages dated December 31, 2002 were published in 2003. Four Sunday pages postdate the August 2024 recording cutoff. Keep them in the archive and filter air dates for a common observation window. Missing months outside program runs have no regular denominator.

The dated file contains 25,238 texts meeting the original rule and 371 delayed pages supported by captions. Together they represent 25,609 unique texts. The delayed pages cover 369 dates and fill 367 previously empty show-dates. The 2011 Special Report comparison changes from 0 to 210 of 256 recorded slots. See `dated_changes.csv` for revised comparisons. Use the earlier `changes.csv` and `history.csv` only to inspect sensitivity to the posting rule.

[Fox's July 20, 2011 Iowa panel](https://www.foxnews.com/transcript/2012-iowa-battle-ground) displays a posting date 274 days later. Its video timestamp supports the printed air date. Of 988 distinct web phrases, 412 matched the [same evening's captions](https://archive.org/details/FOXNEWS_20110720_220000_Special_Report_With_Bret_Baier). The largest nearby count was 26. For nine other delayed pages a nearby day met the threshold instead. None were redated. The comparison covers a selected group of delayed postings. It does not validate all other dates or establish that every accepted text represents an entire program.
