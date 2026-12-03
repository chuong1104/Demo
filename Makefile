.PHONY: test lint api web web-build types demo-data compose

test:
	python -m pytest -q

lint:
	python -m ruff check src services scripts tests

demo-data:
	python scripts/generate_demo_bundle.py

api:
	python -m uvicorn services.api.main:app --reload --port 8000

web:
	cd web && npm run dev

web-build:
	cd web && npm run build

types:
	cd web && npx openapi-typescript http://localhost:8000/openapi.json -o src/lib/api/schema.d.ts

compose:
	docker compose -f docker/docker-compose.yml up --build

