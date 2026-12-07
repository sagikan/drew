<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/logo-dark.svg" />
    <img src=".github/assets/logo-light.svg" alt="Drew" height="64" />
  </picture>
</h1>

[![Deploy](https://github.com/sagikan/drew/actions/workflows/deploy.yml/badge.svg)](https://github.com/sagikan/drew/actions/workflows/deploy.yml)
[![CI](https://github.com/sagikan/drew/actions/workflows/ci.yml/badge.svg)](https://github.com/sagikan/drew/actions/workflows/ci.yml)

An ML-based artist that draws what you ask for on a grid.

## Stack

| Layer | Tech |
|---|---|
| Frontend | React single-page app built with Vite (JS, plain CSS); the grid is a canvas |
| Backend | Python FastAPI served by uvicorn |
| Model | Pluggable drawers behind one interface; a deterministic placeholder until a trained model lands |
| Database | PostgreSQL, optional: keeps every prompt with its drawing |
| Testing | Vitest and React Testing Library; pytest against a real PostgreSQL |
| Hosting | GitHub Pages (frontend), Render (backend), Neon (database) |
| DevOps | GitHub Actions and Dependabot |

## Repo Layout

```
.
├── backend/
│   ├── schema.sql           # full database schema (safe to re-run; applied on every deploy)
│   ├── requirements.txt     # runtime dependencies (requirements-dev.txt adds the tools)
│   ├── STATE_MACHINES.md    # every status table in the API
│   ├── tests/               # pytest suite, mirroring drew/ and devtools/ (db/ holds the database guard)
│   ├── devtools/            # local MCP server for development sessions: tests, routes, limits (never runs on Render)
│   └── drew/
│       ├── main.py          # create_app(): middleware, routes, error handlers
│       ├── routes.py        # /api/health, /api/draw
│       ├── config.py        # settings from the environment
│       ├── db.py            # optional storage of drawings
│       ├── middleware.py    # security headers, body size limit
│       ├── ratelimit.py     # per-caller limit on drawings
│       ├── drawer/          # the models: base.py (interface, Drawing), registry.py, placeholder.py
│       └── shared/          # state machine helper
├── frontend/
│   ├── STATE_MACHINES.md    # every status table on the page
│   ├── tests/               # test setup
│   └── src/
│       ├── App.jsx, main.jsx, index.css
│       ├── components/      # DotGrid (canvas), PromptBox
│       ├── hooks/           # useMachine
│       └── lib/             # API client, grid geometry, canvas renderer, state machines
├── render.yaml              # Render Blueprint for the API
└── .github/                 # workflows and Dependabot config
```

## API

| Route | Does |
|---|---|
| `GET /api/health` | Liveness check; the page calls it on load to wake a sleeping server |
| `POST /api/draw` | `{ "prompt": "a cat" }` → `{ "size": 32, "strokes": [[[x, y], ...], ...], "model": "placeholder" }` |

> • Points are dots on a `size` × `size` grid, `(0, 0)` at the top left; a stroke joins its points in order<br>
> • Errors come back as `{ "error": "..." }`, worded for the page to show as-is<br>
> • Prompts are capped at 500 characters, bodies at 8 KB, and drawings at 20 per minute per caller

## Adding a Model

1. Write a class with a `name` and a `draw(prompt, size)` that returns a list of strokes, in `backend/drew/drawer/`
2. Register it in `MODELS` in `backend/drew/drawer/registry.py`
3. Set `DREW_MODEL` to its name

> • `load_drawer` builds the model once per process at startup, so load weights in `__init__`<br>
> • `draw` runs in a worker thread, so CPU-bound inference doesn't block the server<br>
> • Every result is validated against the grid before it's sent

## Local Development

```bash
# API on :8000
cd backend
python3 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
cp .env.example .env
.venv/bin/uvicorn drew.main:create_app --factory --reload --env-file .env

# Page on :5173 (Vite forwards /api to :8000)
cd frontend
npm install
npm run dev
```

## Testing

| Command | Folder | Where | What it runs |
|---|---|---|---|
| `npm test` | `frontend/` | Anywhere | Grid geometry, canvas renderer, state machines, API client, prompt box and app, in jsdom |
| `npm run lint` | `frontend/` | Anywhere | ESLint |
| `.venv/bin/pytest` | `backend/` | Anywhere | Every route, the models, settings, rate limits, state machines, the dev tools and the database guard, with the database and network blocked |
| `pytest -m db` | `backend/` | GitHub Actions | Database tests against a throwaway PostgreSQL (`TEST_DATABASE_URL`, checked by `tests/db/guard.py`) |
| `.venv/bin/ruff check . && .venv/bin/ruff format --check .` | `backend/` | Anywhere | Lint and formatting |

> Frontend tests sit next to the code they cover, in `__tests__/` folders; backend tests mirror `drew/` in `tests/`
