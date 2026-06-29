.PHONY: install dev test regression report lint coverage clean example

install:
	pip install -e .

dev:
	pip install -e ".[dev,accelerate]"

test:
	pytest -q --deselect tests/test_download.py

regression:
	pytest -q tests/regression -v

report:
	python -m tests.regression.generate_report

coverage:
	pytest --cov=etas --cov-report=term-missing

lint:
	ruff check etas tests

example:
	python examples/01_download_california.py

clean:
	rm -rf build dist *.egg-info .pytest_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
