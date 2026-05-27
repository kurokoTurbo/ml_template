# Repository Guidelines

## Project Structure & Module Organization

- `main.py` contains the application entry point and should stay small; move reusable logic into dedicated modules as the project grows.
No `tests/` or asset directories exist yet. When adding tests, create `tests/` at the repository root. Put static inputs, sample images, or fixtures under `tests/fixtures/` or `assets/`.

## Build, Test, and Development Commands

- `uv run main.py` runs the current application entry point.
- `uv sync` installs the project in editable mode once packaging support is added.
- `uv run pytest` should be the standard test command after adding `pytest` and a `tests/` directory.