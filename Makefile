PYTHON ?= python
export PYTHONPATH := src

.PHONY: setup data pipeline report all app test lint clean

setup:
	$(PYTHON) -m pip install -e ".[dev,report]"

data:
	$(PYTHON) -m riskbridge.data.load --config configs/base.yaml

pipeline:
	$(PYTHON) -m riskbridge.pipeline --config configs/base.yaml

report:
	$(PYTHON) -m riskbridge.reporting --config configs/base.yaml

all: data pipeline report

app:
	$(PYTHON) -m streamlit run src/riskbridge/app.py

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check src tests

clean:
	rm -rf reports/*.csv reports/*.json reports/*.md reports/*.pdf reports/*.parquet \
		reports/figures/*.png reports/figures/pdf
