.PHONY: env env-dev test vectors clean help

PYTHON ?= python3
VENV := .venv
PIP := $(VENV)/bin/pip
PY := $(VENV)/bin/python

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  %-15s %s\n", $$1, $$2}'

# ── Environment ─────────────────────────────────────────────

env: $(VENV)/bin/activate ## Create venv and install core dependencies
$(VENV)/bin/activate: requirements.txt
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	@touch $(VENV)/bin/activate

env-dev: env ## Install dev/test dependencies on top of core
	$(PIP) install pytest pytest-cov black ruff

# ── Test vectors ────────────────────────────────────────────

vectors: env ## (Re)generate all test vectors under test_vectors/
	$(PY) test_vectors/generate.py

vectors-list: ## List test vectors that would be generated
	$(PYTHON) test_vectors/generate.py --list

# ── Pipeline ────────────────────────────────────────────────

demo: env ## Run the pipeline in demo mode (synthetic room IR)
	$(PY) run_pipeline.py --demo

demo-optimise: env ## Run demo with gradient-based optimisation
	$(PY) run_pipeline.py --demo --optimise

# ── Quality ─────────────────────────────────────────────────

test: env-dev ## Run the test suite
	$(VENV)/bin/pytest tests/ -v

lint: env-dev ## Lint with ruff
	$(VENV)/bin/ruff check pipeline/ test_vectors/ run_pipeline.py

format: env-dev ## Format with black
	$(VENV)/bin/black pipeline/ test_vectors/ run_pipeline.py

# ── Cleanup ─────────────────────────────────────────────────

clean: ## Remove venv, caches, and generated output
	rm -rf $(VENV) output/ __pycache__ pipeline/**/__pycache__
	rm -rf .pytest_cache .ruff_cache

clean-vectors: ## Remove generated test vectors (re-run 'make vectors' to recreate)
	rm -rf test_vectors/impulse_responses/*.wav
	rm -rf test_vectors/excitation_signals/*.wav
	rm -rf test_vectors/perceptual_pairs/
	rm -rf test_vectors/target_curves/*.npy
	rm -f test_vectors/manifest.json
