PYTHON ?= python
VENV_PYTHON ?= .venv/bin/python

.PHONY: install index benchmark serve test lint clean

install:
	$(PYTHON) -m pip install -e ".[dev]"

index:
	$(PYTHON) -m src.retrieval.indexer --rebuild

benchmark:
	$(PYTHON) -m src.eval.run_benchmark

serve:
	$(PYTHON) -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

test:
	$(PYTHON) -m pytest tests/ -v

lint:
	$(PYTHON) -m ruff check src tests

clean:
	rm -rf data/indexes .pytest_cache .ruff_cache
