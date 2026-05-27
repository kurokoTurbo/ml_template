# Repository Guidelines

## Project Structure & Module Organization

- `main.py` contains the application entry point and should stay small; move reusable logic into dedicated modules as the project grows.
- `pyproject.toml` stores project metadata, Python version requirements, and dependencies.
- `README.md` is reserved for user-facing project documentation.
- `.python-version` pins local development to Python 3.13.
- `.gitignore` excludes Python build artifacts, bytecode, and the local `.venv`.

No `tests/` or asset directories exist yet. When adding tests, create `tests/` at the repository root. Put static inputs, sample images, or fixtures under `tests/fixtures/` or `assets/`.

## Build, Test, and Development Commands

- `python main.py` runs the current application entry point.
- `python -m venv .venv` creates a local virtual environment.
- `source .venv/bin/activate` activates the virtual environment on Linux/macOS.
- `python -m pip install -e .` installs the project in editable mode once packaging support is added.
- `python -m pytest` should be the standard test command after adding `pytest` and a `tests/` directory.

There is no dedicated build step configured yet.

## Coding Style & Naming Conventions

Use Python 3.13 syntax and keep code compatible with `requires-python = ">=3.13"`. Follow PEP 8: 4-space indentation, `snake_case` for functions and variables, `PascalCase` for classes, and uppercase names for constants.

Prefer small, focused functions. Keep side effects behind `if __name__ == "__main__":` so modules remain importable in tests.

No formatter or linter is configured yet. If introduced, configure it in `pyproject.toml`.

## Testing Guidelines

Add tests under `tests/` using filenames like `test_main.py` or `test_<module>.py`. Test functions should be named `test_<behavior>()`.

Cover new behavior with focused unit tests. For vision code, keep small deterministic fixtures in version control and document large external datasets separately.

## Commit & Pull Request Guidelines

This repository has no commit history yet, so no local convention is established. Use concise imperative commit messages, for example `Add image preprocessing entry point` or `Document setup commands`.

Pull requests should include a short summary, testing performed, and any relevant screenshots or sample outputs for visual changes. Link related issues when available and note new dependencies or configuration changes.

## Security & Configuration Tips

Do not commit virtual environments, generated build artifacts, credentials, or large datasets. Keep secrets in environment variables or local ignored files, and document required configuration in `README.md`.
