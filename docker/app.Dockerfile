# ---- Stage 1: Build giao diện Next.js ra HTML/CSS/JS tĩnh ----
FROM node:20-alpine AS web-builder
WORKDIR /web
COPY web/package.json ./
RUN npm install --no-audit --no-fund
COPY web ./
ENV NEXT_PUBLIC_API_URL=""
RUN npm run build

# ---- Stage 2: FastAPI + ONNX Runtime phục vụ cả API, WebSocket và Web tĩnh ----
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app

COPY pyproject.toml ./
COPY src ./src
COPY requirements ./requirements
RUN pip install --no-cache-dir -e . -r requirements/serve.txt

COPY scripts ./scripts
COPY splits ./splits
COPY services ./services
COPY --from=web-builder /web/out ./web_dist

ENV EFCIL_WEB_DIST=/app/web_dist \
    EFCIL_BUNDLE_ROOT=/bundles \
    EFCIL_RUN_ROOT=/runs \
    EFCIL_RUNTIME=auto \
    PORT=8000

EXPOSE 8000
CMD ["sh", "-c", "uvicorn services.api.main:app --host 0.0.0.0 --port ${PORT}"]

