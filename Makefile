PY ?= python3.11
VENV ?= .venv
BIN := $(VENV)/bin
COMPOSE ?= docker compose

.PHONY: help venv install lint typecheck test test-unit test-web up down demo logs models fmt

help:
	@grep -E '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) | awk -F':.*?## ' '{printf "  %-12s %s\n", $$1, $$2}'

venv: ## create virtualenv with worker+api in editable mode
	$(PY) -m venv $(VENV)
	$(BIN)/pip install -U pip
	$(BIN)/pip install -e "worker[dev]" -e "api[dev]"

lint: ## ruff
	$(BIN)/ruff check worker api tests eval scripts

typecheck: ## mypy
	$(BIN)/mypy worker/src/pothole api/src/pothole_api

test-unit: ## fast tests, no database needed
	$(BIN)/pytest -q tests/unit

test: ## all tests (needs PostGIS: `make db` or POTHOLE_TEST_DATABASE_URL)
	$(BIN)/pytest -q tests

test-web: ## web typecheck + unit tests
	cd web && npm ci && npm run typecheck && npm test

db: ## start only PostGIS for local tests
	$(COMPOSE) up -d db

configs/device.yaml:
	cp configs/device.example.yaml configs/device.yaml
	@echo "Created configs/device.yaml from the example: calibrate it (README > Calibration)."

models: ## download open models (face + plate blur) and BMC ward boundaries
	./scripts/download_models.sh

up: configs/device.yaml ## build and start the full stack
	mkdir -p models data/osm
	$(COMPOSE) up -d --build

demo: ## start the stack with mock detector/privacy and upload synthetic drives
	mkdir -p models data/osm
	POTHOLE_DETECT_BACKEND=mock POTHOLE_FACE_DETECTOR=mock POTHOLE_PLATE_DETECTOR=mock POTHOLE_SNAP_ENABLED=false \
	  $(COMPOSE) up -d --build
	$(BIN)/python scripts/demo.py
	@echo "Open http://localhost:8080"

down: ## stop the stack
	$(COMPOSE) down

logs:
	$(COMPOSE) logs -f --tail=100
