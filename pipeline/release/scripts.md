# Reproduce the 2003–2022 tables

Extract scripts.zip into a clean directory. In that directory, extract metadata.zip into data/ and place the restricted dialogue.parquet alongside data/pages.csv. Use Python 3.12 or newer in a fresh environment.

```sh
python -m pip install 'pyarrow>=21'
python data/verify_distribution.py data
python -m pipeline.release.rebuild data rebuilt
for file in rebuilt/*.csv; do
    cmp "$file" "data/$(basename "$file")" || exit 1
done
```

The comparison should print nothing. The rebuild reads program periods and recording references, generates expected dates, and checks each dialogue record against its page metadata. It classifies notices and estimates how much of the broadcast each page covers. It writes pages, calendar, coverage, exceptions, year, month, show_year and show_month as CSVs.

Source selection, show and date assignments, notice openings, caption comparisons and the program periods are supplied inputs. The separate Fox Report check uses Vanderbilt evidence and is outside this rebuild. Agreement tests reproducibility. It cannot establish whether a scheduled episode aired or whether a show assignment was correct.

## Review possible duplicates separately

```sh
python -m pip install 'scipy>=1.15' 'rapidfuzz>=3.10'
python -m pipeline.duplicates.duplicates --input data/dialogue.parquet --out reuse
```

The detector retrieves candidate URL pairs using shared word sequences, then measures overlap in both directions and aligns the texts. Inspect candidates.csv, pairs.csv and passages.csv. A shared interview can appear in two distinct programs. Review the word spans before excluding either page. This step never changes the input or the coverage tables.
