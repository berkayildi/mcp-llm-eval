.PHONY: setup build start test clean e2e benchmark benchmark-retrieval benchmark-embeddings

VENV := .venv
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

setup:
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[dev]"
	$(PIP) install anthropic openai google-genai

build:
	$(PYTHON) -m build

start:
	$(PYTHON) -m mcp_llm_eval.server

test:
	$(VENV)/bin/pytest tests/ -v

e2e:
	@if [ -f .env ]; then set -a && . .env && set +a; fi && \
	PATH="$(VENV)/bin:$$PATH" bash eval/e2e.sh

benchmark:
	@if [ ! -f .env ]; then echo "Error: .env required with provider keys"; exit 1; fi
	@set -a && . ./.env && set +a && uvx --with anthropic --with openai --with google-genai \
		mcp-llm-eval run --config .eval-gate.yml --dataset eval/dataset.json --output-dir eval/results

benchmark-retrieval:
	@if [ ! -f .env ]; then echo "Error: .env required with provider keys"; exit 1; fi
	@set -a && . ./.env && set +a && uvx --with anthropic --with openai --with google-genai \
		mcp-llm-eval evaluate-rag \
		--dataset eval/retrieval_dataset.jsonl \
		--corpus eval/retrieval_corpus.jsonl \
		--config .eval-gate.yml \
		--output-dir eval/results

benchmark-embeddings:
	@if [ ! -f .env ]; then echo "Error: .env required with provider keys"; exit 1; fi
	@set -a && . ./.env && set +a && uvx --with anthropic --with openai --with google-genai --with numpy \
		mcp-llm-eval evaluate-rag-multi \
		--dataset eval/retrieval_dataset.jsonl \
		--corpus eval/retrieval_corpus.jsonl \
		--config eval/.eval-gate-embeddings.yml \
		--output-dir eval/results

clean:
	rm -rf $(VENV) dist/ build/ *.egg-info/ src/*.egg-info/
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	rm -rf .pytest_cache/ .coverage htmlcov/
