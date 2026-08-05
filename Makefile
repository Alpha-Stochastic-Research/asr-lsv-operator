.PHONY: install test lint notebook demo clean

install:
	python -m pip install -e ".[dev]"

test:
	pytest

lint:
	ruff check src tests scripts

notebook:
	jupyter lab notebooks/01_projection_consistent_lsv_operator.ipynb

demo:
	python scripts/run_demo.py

clean:
	rm -rf build dist .pytest_cache .ruff_cache .mypy_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
