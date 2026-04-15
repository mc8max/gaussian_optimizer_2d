.PHONY: install run test lint clean

install:
	uv sync

run:
	uv run python -m gaussian_optimizer_2d

test:
	uv run pytest tests/

lint:
	uv run ruff check src/ tests/

clean:
	rm -rf .venv __pycache__ dist
