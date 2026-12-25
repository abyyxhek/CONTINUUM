# Repository Counts

This page lists the counts the documentation quotes, a one-line command that produces each one, and the files that must be updated when a count changes.

Recount with the repository root as the working directory.

## Modules

- Count: 160
- Command:

  ```bash
  python -c "from pathlib import Path; print(sum(1 for p in Path('src/continuum').rglob('*.py') if '__pycache__' not in p.parts and p != Path('src/continuum/__init__.py')))"
  ```

- Files that quote it: `README.md`, `README.es.md`, `README.ja.md`, `README.ko.md`, `README.pt-BR.md`, `README.zh-CN.md`, `docs/architecture.html`

## Test files

- Count: 319
- Command:

  ```bash
  python -c "from pathlib import Path; print(sum(1 for p in Path('tests').rglob('test_*.py') if '__pycache__' not in p.parts))"
  ```

- Files that quote it: `README.md`, `README.es.md`, `README.ja.md`, `README.ko.md`, `README.pt-BR.md`, `README.zh-CN.md`, `docs/architecture.html`

## Collected tests

- Count: 6251
- Command:

  ```bash
  python -m pytest --collect-only -q -p no:cacheprovider
  ```

- Files that quote it: `README.md`, `README.es.md`, `README.ja.md`, `README.ko.md`, `README.pt-BR.md`, `README.zh-CN.md`, `CHANGELOG.md`, `docs/CONTRIBUTING_ONBOARDING.md`, `docs/index.html`, `references/install.md`, `references/testing.md`

`tests/test_docs_counts.py` compares the documented total within a tolerance (250) and pins the module, test-file, CLI, and event-type counts to their sources.

## CLI commands

- Count: 58
- Command:

  ```bash
  python -c "from continuum.cli.main import build_parser; print(sum(len(g.choices) for g in build_parser()._subparsers._group_actions if hasattr(g, 'choices')))"
  ```

- Files that quote it: `docs/architecture.html`, `docs/diagrams/architecture.md`, `docs/index.html`, `references/architecture-data.md`

## MCP tools

- Count: 20
- Command:

  ```bash
  python -c "import asyncio; from continuum.mcp.server import build_server; from continuum.storage import SQLiteStorage; s=SQLiteStorage(':memory:'); server,_=build_server(storage=s); print(len(asyncio.run(server.list_tools()))); s.close()"
  ```

- Files that quote it: `docs/architecture.html`, `docs/diagrams/architecture.md`, `docs/index.html`, `references/architecture-data.md`, `docs/api/mcp.md`, `docs/UPGRADE_SPEC.md`, `docs/TESTING_MCP.md`, `docs/assets/architecture.svg`
