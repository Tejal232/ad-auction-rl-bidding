PY ?= python

.PHONY: install lint test coverage docker-build up batch simulate train ope pipeline clean

install:
	$(PY) -m pip install -e ".[dev]"

lint:
	ruff check src tests

test:
	$(PY) -m pytest -q

# Coverage lives here, never in pytest addopts.
coverage:
	$(PY) -m coverage run -m pytest -q
	$(PY) -m coverage report -m --include="src/pacing/*"

docker-build:
	docker build -t ad-auction-rl-bidding .

up:
	docker compose up --build api

batch:
	docker compose --profile batch run --rm batch

simulate:
	$(PY) -m pacing.cli simulate --days 30

train:
	$(PY) -m pacing.cli train

ope:
	$(PY) -m pacing.cli ope

pipeline:
	$(PY) -m pacing.cli pipeline --days 30

clean:
	rm -rf .pytest_cache .ruff_cache .coverage
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
