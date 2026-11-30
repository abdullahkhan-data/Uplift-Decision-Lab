# Developer tasks. Every target runs through uv, so the locked environment is used.
.DEFAULT_GOAL := help
UV ?= uv
# Committed results were produced single-threaded; it also avoids OpenMP oversubscription.
export OMP_NUM_THREADS ?= 1

.PHONY: help install lint format typecheck test check reproduce reproduce-synthetic \
        reproduce-hillstrom reproduce-hillstrom-conversion serve-site serve-api docker clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-22s %s\n", $$1, $$2}'

install: ## Install the package with all extras and dev tools, plus git hooks
	$(UV) sync --all-extras
	$(UV) run pre-commit install

lint: ## Ruff lint (incl. bandit-style security rules)
	$(UV) run ruff check

format: ## Apply ruff formatting and safe fixes
	$(UV) run ruff format
	$(UV) run ruff check --fix

typecheck: ## mypy --strict
	$(UV) run mypy

test: ## Tests with the 90% coverage gate
	$(UV) run pytest

check: lint typecheck test ## Everything CI runs (except the dependency audit)
	$(UV) run ruff format --check

reproduce-synthetic: ## Synthetic validation run -> results/synthetic + site data
	$(UV) run uplift run --config configs/synthetic.yaml --out runs/synthetic
	$(UV) run python scripts/publish_run.py runs/synthetic synthetic

reproduce-hillstrom: ## Hillstrom run (downloads and verifies the data) -> results/hillstrom + site data
	$(UV) run uplift run --config configs/hillstrom.yaml --out runs/hillstrom
	$(UV) run python scripts/publish_run.py runs/hillstrom hillstrom

reproduce-hillstrom-conversion: ## Hillstrom run with purchases as the outcome
	$(UV) run uplift run --config configs/hillstrom-conversion.yaml --out runs/hillstrom-conversion
	$(UV) run python scripts/publish_run.py runs/hillstrom-conversion hillstrom-conversion

reproduce: reproduce-hillstrom reproduce-hillstrom-conversion reproduce-synthetic ## Re-create every committed result

serve-site: ## Preview the static site at http://localhost:8001
	$(UV) run python -m http.server 8001 --directory site

serve-api: ## Scoring API for the Hillstrom run at http://127.0.0.1:8000/docs
	$(UV) run uplift serve --run runs/hillstrom

docker: ## Build the scoring-service image
	docker build -t uplift-decision-lab:0.1.0 .

clean: ## Remove caches and local runs
	rm -rf .mypy_cache .ruff_cache .pytest_cache .hypothesis htmlcov .coverage coverage.xml runs
