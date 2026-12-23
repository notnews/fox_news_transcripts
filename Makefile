.PHONY: check archive archive-check credits duplicates inventory

check:
	uv sync --frozen --group dev
	uv run --frozen --group dev ruff check .
	uv run --frozen --group dev ruff format --check .
	uv run --frozen --group dev pytest -q

archive:
	uv run --frozen python -m fox_news_transcripts.export

archive-check:
	uv run --frozen python -m fox_news_transcripts.validate data/fox_2003_2022

credits:
	uv run --frozen python -m fox_news_transcripts.credits

inventory:
	uv run --frozen python -m fox_news_transcripts.inventory

duplicates:
	uv run --frozen --group duplicates python -m fox_news_transcripts.deduplicate \
		--input data/fox_2003_2022/dialogue.parquet --out data/duplicates
