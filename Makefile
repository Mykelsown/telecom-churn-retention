PYTHON ?= python
export PYTHONPATH := src

.PHONY: install run synthetic test clean

install:  ## install dependencies
	$(PYTHON) -m pip install -r requirements.txt

run:  ## full analysis on data/: charts in output/fig, numbers in output/results.json
	$(PYTHON) -m churn --data-dir data --out-dir output

synthetic:  ## create schema-identical fake data in data/ and run on it
	$(PYTHON) scripts/make_synthetic_data.py --out data
	$(PYTHON) -m churn --data-dir data --out-dir output --any-size

test:  ## run the test suite
	$(PYTHON) -m pytest -q

clean:
	rm -rf output .pytest_cache
