.PHONY: install install-dev lint format typecheck test pre-commit

install:
pip install -r requirements.txt

install-dev: install
pip install -r requirements-dev.txt

lint:
ruff check .

format:
black .
ruff format .

typecheck:
mypy

pre-commit:
pre-commit run --all-files
touch .pre-commit-ran

test:
pytest
