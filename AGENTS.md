# Repository Guidelines

## Project Structure

This repository contains two applications. `backend/app/` holds the FastAPI service and race replay, simulation, predictive maintenance, strategy, and decision modules; `backend/tests/` contains pytest tests. Downloaded race data lives under `backend/data/` and is not committed. `frontend/src/app/` contains Next.js routes, `frontend/src/components/` the dashboard UI, and `frontend/src/lib/` shared data and formatting logic. Frontend tests sit beside the code they cover. Public assets are in `frontend/public/`.

## Build, Test, and Development

Install backend dependencies with `cd backend; uv sync`; fetch the Le Mans datasets with `uv run python -m app.data.fetch`. Run the API using `uv run uvicorn app.api.main:app --reload --port 8000`. In `frontend/`, run `npm ci` and `npm run dev` to start the UI.

Backend checks: `uv run pytest` (all tests), `uv run pytest -m "not realdata"` (fast tests without race data), `uv run ruff check .`, and `uv run ruff format --check .`. Frontend checks: `npm test`, `npm run typecheck`, `npm run lint`, and `npm run build`.

## Coding Style and Naming

Use the existing patterns in the relevant module. Python targets 3.12, uses 4-space indentation, a 100-character line limit, and Ruff rules configured in `backend/pyproject.toml`. Name Python tests `test_*.py`. Frontend uses TypeScript and ESLint; use PascalCase for React components and camelCase for functions, hooks, and variables. Keep tests near frontend code and use `.test.ts` or `.test.tsx` suffixes.

## Testing Guidelines

Pytest is configured in `backend/pyproject.toml`; mark tests requiring downloaded race files as `realdata`. Vitest and Testing Library cover frontend utilities and components. Run the relevant checks when changing either application; run the full backend suite when data-dependent behavior changes.

## Commits and Pull Requests

Recent commits use short, descriptive subjects, often prefixed with a phase (for example, `Phase 4: The Strategy Engine`). Follow that style or describe the change directly. Pull requests should summarize behavior changes, list validation commands and results, link related issues when available, and include screenshots for visible UI changes.

## Configuration and Agent Notes

Keep secrets and local configuration out of commits; use `frontend/.env.example` as the frontend template. Before editing frontend code, read `frontend/AGENTS.md` for the installed Next.js guidance. Do not commit downloaded race datasets or generated local environment files.
