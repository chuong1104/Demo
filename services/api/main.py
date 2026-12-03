from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .routers import bundles, cameras, health, predict, research, stream, video
from .settings import ROOT_DIR, settings


def create_app() -> FastAPI:
    app = FastAPI(
        title="EFCIL Identity-Regularized Transport API",
        version="1.0.0",
        description="Backend phục vụ Demo Hội đồng & Hệ thống Camera AI (Exemplar-Free Class-Incremental Learning)",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    for r in (health, bundles, predict, video, research, cameras):
        app.include_router(r.router, prefix="/api")
    app.include_router(stream.router, prefix="/ws")

    demo_assets = ROOT_DIR / "web" / "public" / "demo-assets"
    if demo_assets.exists():
        app.mount("/demo-assets", StaticFiles(directory=str(demo_assets)), name="demo_assets")

    if settings.web_dist and settings.web_dist.exists():
        app.mount("/", StaticFiles(directory=str(settings.web_dist), html=True), name="web")

    return app


app = create_app()

