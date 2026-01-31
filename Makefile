# Streamlined Makefile for Unified Multi-Turn LLM Evaluation Framework

.PHONY: help install test lint format clean setup download-datasets \
	    docker-build docker-down docker-logs docker-clean \
	    calibration e2e-stage1 e2e-stage2 e2e-stage3 e2e-stage4 \
	    e2e-stage5 e2e-stage6 e2e-stage7 e2e-stage8 e2e-all dashboard-up dashboard-down

help:
	@echo "╔════════════════════════════════════════════════════════════════╗"
	@echo "║  Unified Multi-Turn LLM Evaluation Framework                  ║"
	@echo "╚════════════════════════════════════════════════════════════════╝"
	@echo ""
	@echo "📋 LOCAL DEVELOPMENT:"
	@echo "  make install        Install Python dependencies"
	@echo "  make test           Run pytest suite"
	@echo "  make lint           Run ruff + mypy"
	@echo "  make format         Format code with ruff"
	@echo "  make clean          Remove Python build artifacts"
	@echo ""
	@echo "⚙️  WORKFLOWS:"
	@echo "  make calibration    Run two-phase judge calibration (Docker)"
	@echo "  make e2e-stage1..8  Run individual E2E pipeline stages"
	@echo "  make e2e-all        Execute stages 1→8 sequentially"
	@echo "  make dashboard-up   Start dashboard container"
	@echo "  make dashboard-down Stop dashboard container"
	@echo ""
	@echo "🐳 DOCKER UTILITIES:"
	@echo "  make docker-build   Build Docker images"
	@echo "  make docker-down    Stop all containers"
	@echo "  make docker-logs    Tail container logs"
	@echo "  make docker-clean   Remove containers + images"
	@echo ""
	@echo "📊 DATA & SETUP:"
	@echo "  make setup              Create .env from template"
	@echo "  make download-datasets  Fetch benchmark datasets"
	@echo ""
	@echo "Default goal: help"

#############################################################################
# LOCAL DEVELOPMENT
#############################################################################

install:
	python3 -m pip  install -r requirements.txt
	python3 -m pip  install -e .

test:
	pytest -v

lint:
	ruff check llm_eval
	mypy llm_eval

format:
	ruff format llm_eval

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	rm -rf build dist *.egg-info

#############################################################################
# DOCKER UTILITIES
#############################################################################

docker-build:
	docker-compose build

docker-down:
	docker-compose down

docker-logs:
	docker-compose logs -f

docker-clean:
	docker-compose down -v --rmi local
	docker system prune -f

#############################################################################
# DATA & SETUP
#############################################################################

setup:
	@if [ ! -f .env ]; then \
		cp docker/env.template .env; \
		echo "✅ Created .env file from template"; \
		echo "⚠️  Edit .env and add your API keys for production"; \
	else \
		echo "ℹ️  .env file already exists"; \
	fi

download-datasets:
	bash scripts/download_datasets.sh

#############################################################################
# CALIBRATION & E2E PIPELINE SHORTCUTS
#############################################################################

calibration:
	docker-compose --profile calibration run --rm calibration

e2e-stage1:
	docker-compose --profile e2e run --rm e2e-stage1

e2e-stage2:
	docker-compose --profile e2e run --rm e2e-stage2

e2e-stage3:
	docker-compose --profile e2e run --rm e2e-stage3

e2e-stage4:
	docker-compose --profile e2e run --rm e2e-stage4

e2e-stage5:
	docker-compose --profile e2e run --rm e2e-stage5

e2e-stage6:
	docker-compose --profile e2e run --rm e2e-stage6

e2e-stage7:
	docker-compose --profile e2e run --rm e2e-stage7

e2e-stage8:
	docker-compose --profile e2e run --rm e2e-stage8

e2e-all:
	$(MAKE) e2e-stage1 && \
	$(MAKE) e2e-stage2 && \
	$(MAKE) e2e-stage3 && \
	$(MAKE) e2e-stage4 && \
	$(MAKE) e2e-stage5 && \
	$(MAKE) e2e-stage6 && \
	$(MAKE) e2e-stage7 && \
	$(MAKE) e2e-stage8

dashboard-up:
	docker-compose --profile dashboard up -d dashboard

dashboard-down:
	docker-compose --profile dashboard down

#############################################################################
# DEFAULT
#############################################################################

.DEFAULT_GOAL := help
