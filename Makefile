.PHONY: check

check:
	uv sync --frozen --group dev
	uv run ruff check .
	uv run ruff format --check .
	uv run pytest -q

include pipeline/history.mk

.PHONY: archive-inputs
archive-inputs:
	uv run --frozen python -m pipeline.release.prepare

ARCHIVE = data/audit/fox_2003_2022
.PHONY: archive extent archive-tables archive-summaries archive-check archive-package
archive: archive-package

extent: archive-inputs
	uv run --frozen python -m pipeline.release.extent

archive-tables: extent
	uv run --frozen python -m pipeline.release.distribution

archive-summaries: archive-tables
	uv run --frozen python pipeline/release/summarize_archive.py $(ARCHIVE)

archive-check:
	uv run --frozen python pipeline/release/verify_distribution.py $(ARCHIVE)

archive-package: archive-summaries
	$(MAKE) archive-check
	uv run --frozen python -m pipeline.release.package_archive
