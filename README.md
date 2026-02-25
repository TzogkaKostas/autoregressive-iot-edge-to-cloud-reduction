Project Setup (WSL + uv + Python 3.12)
=====================================

This project uses uv to manage a local virtual environment and dependencies, and uses Python 3.12
without changing your WSL system Python (e.g., 3.8).

Prerequisites
-------------
- WSL (Ubuntu recommended)
- curl installed

Check curl:
  curl --version

1) Install uv
-------------
  curl -LsSf https://astral.sh/uv/install.sh | sh

Reload your shell so uv is on PATH:
  exec $SHELL -l

Verify:
  uv --version

2) Install Python 3.12 (via uv)
-------------------------------
Install:
  uv python install 3.12

Confirm:
  uv python list

3) Create / Recreate the virtual environment (.venv)
----------------------------------------------------
From the project root:
  uv venv --python 3.12

Activate:
  source .venv/bin/activate
  python --version

4) Install dependencies
-----------------------
If this repo uses pyproject.toml + uv lockfile:
  uv sync --dev

If this repo uses requirements.txt:
  uv pip install -r requirements.txt

5) Common commands
------------------
Run Python:
  uv run python -V

Run tests:
  uv run pytest

Lint:
  uv run ruff check .

Format (if configured):
  uv run ruff format .

6) Add / remove dependencies (maintainers)
------------------------------------------
Add runtime dependency:
  uv add <package>

Add dev dependency:
  uv add --dev <package>

Remove dependency:
  uv remove <package>

Lock dependencies:
  uv lock

Sync exactly to the lockfile:
  uv sync --dev

7) Verify interpreter + environment
-----------------------------------
Show interpreter path + version:
  uv run python -c "import sys; print(sys.executable); print(sys.version)"

List installed packages:
  uv pip list

8) Reset the environment (fix issues)
-------------------------------------
  deactivate 2>/dev/null || true
  rm -rf .venv
  uv venv --python 3.12
  uv sync --dev

9)
-------------------------------------
python3 run_simulation.py --debug
or
python3 run_experiments.py -m


Notes
-----
- .venv/ is local to this project and should typically be in .gitignore.
- uv manages Python versions per project, so you don’t need to replace system Python.
