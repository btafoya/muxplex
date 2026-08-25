# muxplex — Claude Code context

**`AGENTS.md` is the authoritative conventions doc.** Read it before any
non-trivial change — especially the sections on the API as a public contract,
the terminal-input RCE fence, test safety rails, and the tmux-kit pin/tag
agreement. This file is a thin pointer + the few facts that must be in
Claude's auto-loaded context to avoid catastrophe; it does not restate
AGENTS.md.

## Commands

```bash
uv sync --extra dev          # install dev deps (uv, not pip/npm)
make test                    # BOTH suites in a Digital Twin Universe container (recommended)
make test-host               # escape hatch: pytest on host (conftest guard refuses if live muxplex up)
uv run pytest                # python suite (integration tests deselected by default; -m integration to run)
node --test frontend/tests/*.mjs   # frontend suite — use the GLOB, never a single file
make check                   # ruff format + ruff check + pyright + container-drift guard
make fmt                     # ruff format only
```

Two suites exist (python + frontend). Both must pass. A frontend-only change
verified against pytest alone shipped a red release at v0.49.0 — don't repeat it.

## Architecture

- `muxplex/` — FastAPI server (uvicorn), tmux session dashboard. Entry: `muxplex.cli:main`.
- `muxplex/frontend/` — vanilla JS PWA, zero package deps (`node:` builtins only, no `package.json`). Tests: `frontend/tests/*.mjs` via `node --test`.
- `client/` — separate `muxplex-client` workspace package (uv workspace member); NOT a runtime dep of the server.
- `muxplex/agent_embedded/` — optional `agent` extra, source-only, not on PyPI.
- `tmux-kit` — external PyPI dep (pinned `==`); also a git source in `[tool.uv.sources]`. Pin and tag must agree (CI guard + `test_tmux_kit_pin_source_agreement.py`).
- `docs/` — `AGENT_GUIDE.md` (driving a running muxplex), `API_SEMANTICS.md` (wire-contract invariants), `plans/`.

## Hazards — do not trigger these (full detail in AGENTS.md)

- **Never broad-kill by process name** on a host running live muxplex — can SIGTERM every tmux session.
- **Never restart a service whose cgroup adopted the tmux server** — loses all sessions. See AGENTS.md §"Two ways to destroy every live tmux session".
- **Tests are structurally isolated** (autouse fixtures in `muxplex/tests/conftest.py`): never weaken a safety rail; `test_safety_rails.py` fails if you do. To reach the real port-killer/`uvicorn.run` a test must opt in with explicit markers.
- **`/api/*` is a public contract** (deck sidecar, federation peers, AI agents use it). Prefer additive changes; new capabilities land API-first, frontend-second.
- **`POST /api/sessions/{name}/input` is RCE by design, default-CLOSED, fenced.** Fence order is load-bearing — see AGENTS.md + `docs/AGENT_GUIDE.md` before touching `terminal_input.py`.
- **Rules never get materialized** into `view["sessions"]` — resolve fresh every read.
- **muxplex must never emit anything that renders on a user's terminal.**

## Release

Push `main` first; tag only once CI is green. Bump `tmux-kit==` pin and its git `tag` together (tag = `v` + version), run `uv lock` in the same commit. See AGENTS.md §"Push main first" and §"tmux-kit pin/tag agreement".

## Style

Python: ruff (format + check) + pyright. Frontend: vanilla JS, `node --test`. Match existing code; this repo's comments are dense and load-bearing — don't strip them.