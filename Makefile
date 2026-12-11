# Install dependencies, run the API and the canvas, and run the tests. Settings come from .env when it exists.

-include .env
export

API_HOST ?= 127.0.0.1
API_PORT ?= 8787
FRONTEND_HOST ?= 127.0.0.1
FRONTEND_PORT ?= 5173

.PHONY: install backend frontend test dev env

install: env
	uv sync --all-groups
	pnpm install --dir frontend

env:
	@test -f .env || (cp .env.example .env && echo "Created .env from .env.example")

backend:
	uv run uvicorn mlblox.main:app --reload --app-dir backend --host $(API_HOST) --port $(API_PORT)

frontend:
	pnpm --dir frontend dev --host $(FRONTEND_HOST) --port $(FRONTEND_PORT)

test:
	uv run pytest -q

dev:
	trap 'kill 0' INT TERM EXIT; \
	uv run uvicorn mlblox.main:app --reload --app-dir backend --host $(API_HOST) --port $(API_PORT) & \
	pnpm --dir frontend dev --host $(FRONTEND_HOST) --port $(FRONTEND_PORT)
