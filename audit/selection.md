# What is missing from Fox News Transcripts V3.1?

Run `make selection` with the V3.1 tables under `data/pile/`. The local supplement `data/audit/selection/selection_baseline.zip` includes the source keys, joined tables, code, tests and SHA-256 manifest. This freezes the published screen before any recovery pass. It does not use the experimental duplicate decisions.

A left table enumerates opportunities to observe a program before looking for a web transcript. Keep every row, including zeroes. The two sources measure different things. Do not join them end to end as a single trend.

| Basis | Show dates | Represented | No page | Documented omission | Date review | Screened out |
|---|---:|---:|---:|---:|---:|---:|
| Schedule proxy, 2003–09 | 9,493 | 4,496 | 4,949 | 4 | 40 | 4 |
| Mapped recordings, 2010–24 | 35,311 | 14,662 | 20,537 | 0 | 84 | 28 |

Join `coverage.csv` to the corresponding source on basis, date and show. The mutually exclusive outcomes distinguish a known missing example, no corresponding notice, notices only outside a 0–30 calendar day publication lag, all timely pages excluded by the published screen, and at least one timely included page. A short excerpt counts. `gaps.csv` lists every unrepresented key with available evidence. `monthly.csv` sums show dates, including dates with any notice and any timely page before screening. Missing months without source keys have unknown coverage.

`pages.csv` accounts for all 22,503 inclusive URLs. Match date to air_date and show to notice_show. The 713 pages with blank basis fall outside both frames. Inspect them separately. Word and partial-page totals in coverage use all timely pages before screening. Tag conflicts count all matched pages. No gap is filled here.

## 2003–09 schedule proxy

`schedule_days.csv` has one row per usual show date for five weekday programs and one Sunday program. It uses the weekday schedules advertised by Fox and a full calendar, including holidays. `time_et` gives the advertised first slot for weekday shows. The Sunday row represents the weekly program, with no assumption about local broadcast time. Fox News Sunday is a broadcast network program. Do not count it as a verified cable airing. The five weekday sources are linked in the table. [Fox describes the weekly Sunday series here](https://www.foxnews.com/media/chris-wallace-celebrates-fox-news-sunday-25-years).

The 2003 schedule is projected forward through 2009. Source and support links document the programs at the endpoints. Continuity between them is an assumption. The weekday 9 p.m. proxy switches from Hannity & Colmes to [Hannity on January 12, 2009](https://www.foxnews.com/story/fox-news-channel-to-launch-hannity-next-month), leaving the preceding seven weekdays in January unassigned.

This is a deliberately limited set, not a Fox-wide schedule. A zero may reflect a preemption, a rerun, a missing or erroneous date, lack of publication, or a collector omission. [Vanderbilt's regular Fox coverage](https://researchguides.library.vanderbilt.edu/tvnews/collection-details) begins in March 2004. The Stanford Fox index used in V3.1 begins in 2010.

The next table covers 2003 alone.

| Program | Usual dates | Dates with any notice | Dates with lag 0–30 days | Pages with lag 0–30 days |
|---|---:|---:|---:|---:|
| Your World | 261 | 187 | 187 | 280 |
| Special Report | 261 | 0 | 0 | 0 |
| The O'Reilly Factor | 261 | 36 | 31 | 35 |
| Hannity & Colmes | 261 | 22 | 1 | 1 |
| On the Record | 261 | 37 | 37 | 37 |
| Fox News Sunday | 52 | 0 | 0 | 0 |

The 845 distinct URLs published in 2003 split into 358 partial dialogue pages, 358 commentary pages (192 Talking Points and 166 Common Sense) and 129 review pages. Of the latter, 126 carry weekend business show tags. Both historical collections contain the same 450 older URLs. The refresh adds 395, of which 74 qualify as dialogue. There is no missing or empty file among the 845. This cannot establish how many pages were never discovered.

Of the 358, two notices say December 2002. Conversely 39 pages posted in 2004 say 2003. One is a December 31 notice posted January 2. The other 38 appear 366–406 days after the stated air date. The discrepancy suggests year errors. No year has been silently corrected. The 0–30 day sensitivity check uses the calendar dates in V3.1, without converting publication time to another time zone.

The four `example` links are spot checks. The URL endings and distinctive opening phrases were absent from the V3.1 web tables. The linked Fox pages establish that at least some excerpts actually existed. No random sampling is implied. Do not infer that every /story/ URL is missing. For instance, the Gary Story interview from the schedule source has a matching /transcript/ page.

## 2010–2024 is a recording frame

[Stanford](https://tvnews.stanford.edu/data) supplies 109,524 Fox identifiers through August 20, 2024. `recorded_days.csv` pools aliases by Eastern date and mapped program. `unmapped.csv` preserves 43,020 raw label dates with unknown coverage. Each identifier occurs once across the two files. Times in `time_et` correspond positionally to `identifiers`. Use the original recordings table for the exact label of each identifier. Multiple recordings can include replays. A matching web page cannot identify which airing supplied the text.

Of 4,973 mapped dates with starts only before 6 a.m. Eastern (`overnight_only`), 58 are represented. Of the remaining 30,338, 14,604 are represented. Use both denominators as a sensitivity check. The clock cutoff cannot prove a rerun.

Compare inclusion rates by show, year, weekday and slot. For The Five, use the V3.1 caption panel to compare the same language measure on all usable recorded dates and the subset with website pages, holding the caption source fixed. Such comparisons assess selection on observed recordings. No weighting recovers language for strata with no observations. For 2003 the table describes gaps, not identifiable selection bias.
