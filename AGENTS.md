# Marimo WebAssembly Template — Agent Guide

This is a template repo for exporting marimo notebooks to static HTML/WebAssembly
and deploying to GitHub Pages / Codeberg. Apps use run mode; notebooks use edit mode.
Modules in `modules/` are inlined into apps at build time.

## Quick Start

```bash
# Install dependencies (uv is the package manager)
uv sync

# Export all notebooks and apps to _site/
uv run .github/scripts/build.py

# Or use the root symlink
uv run build.py

# Serve locally for testing
python -m http.server -d _site
```

> **Gotcha:** `uv run` may fail on macOS due to `loro` (a Rust dependency of
> `marimo`). If so, use globally-installed tools directly:
> - `ruff check .` and `ruff format .` (ruff is installed globally)

## Build / Test / Lint / Format

| Task | Command |
|------|---------|
| Export notebooks (build) | `uv run .github/scripts/build.py` |
| Lint | `ruff check .` |
| Format | `ruff format .` |
| Format check | `ruff format --check .` |
| Type check | `uvx ty check --config-file ty.toml` (same as the prek hook) |
| Tests | No test suite exists yet |

Lint and format run via pre-commit hooks (`prek run`). The hooks also run
deptry (dependency check), typos (spell check), tombi (TOML format/lint),
pyupgrade, and zizmor (GitHub Actions security).

## Directory Structure

- `apps/` — Marimo apps (exported with `--mode run`, modules inlined)
- `notebooks/` — Marimo notebooks (exported with `--mode edit`, for display)
- `modules/` — Reusable Python modules, grouped in subpackages (see `ls modules/`)
- `templates/` — Jinja2 templates for the site index page
- `.github/scripts/build.py` — Build/export script (symlinked from root `build.py`)
- `prek.toml` — Pre-commit hooks configuration
- `pyproject.toml` — Project dependencies and tool config
- `uv.lock` — Pinned dependency versions

## Module Inlining

When exporting apps, the build script (`build.py`) inlines all `modules.*`
dependencies directly into each app's Python file before exporting to WASM.
This is done via regex-based import resolution and topological sorting.
Do not change module import patterns without verifying the build still works.

## Code Knowledge Graph

When available, use the global `codebase-memory-mcp` MCP tools (`search_graph`,
`trace_path`, `get_architecture`) for code navigation across Python modules,
configs, and templates.

## Conventions

- Notebook scripts use PEP 723 inline dependencies (`# /// script` block)
- Module functions follow numpydoc-style docstrings
- `.kb/` directory holds informal knowledge base notes (gitignored)
- `AGENTS.md` is tracked and is the canonical instruction file

## Do NOT Touch

- `_site/` — build output
- `uv.lock` — managed by `uv`
- `AGENTS.md` content in this repo is the canonical instruction file (do not
  replace with notebook-creation instructions)

## Verification

Before completing a change, run:
1. `ruff check .` — must pass with no errors (it passes cleanly on `main`; see [tool.ruff] in pyproject.toml)
   - Some errors in `notebooks/`, `apps/`, and `modules/` are intentionally ignored via
     per-file rules due to marimo's reactive programming patterns
2. `uv run .github/scripts/build.py` — build must succeed (may fail on loro/Rust)
   - Alternative: `ruff check .` and `ruff format --check .` verify basic correctness

## Agent Configuration

Contributors using Claude Code may create `.claude/settings.json` locally with
permissions to allow `ruff check`, `ruff format`, and `git` operations while
denying destructive actions like `rm -rf`, `git push`, and `git remote`
modifications.
