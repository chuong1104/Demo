from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]


def _load_dotenv_if_exists(dotenv_path: Path) -> None:
    if not dotenv_path.exists():
        return
    with open(dotenv_path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


_load_dotenv_if_exists(ROOT_DIR / ".env")


def _parse_origins(val: str) -> list[str]:
    if not val:
        return ["http://localhost:3000", "http://127.0.0.1:3000"]
    try:
        parsed = json.loads(val)
        if isinstance(parsed, list):
            return [str(x) for x in parsed]
    except Exception:
        pass
    return [x.strip() for x in val.split(",") if x.strip()]


@dataclass
class Settings:
    bundle_root: Path = field(
        default_factory=lambda: Path(os.environ.get("EFCIL_BUNDLE_ROOT", str(ROOT_DIR / "bundles")))
    )
    run_root: Path = field(
        default_factory=lambda: Path(os.environ.get("EFCIL_RUN_ROOT", str(ROOT_DIR / "runs")))
    )
    runtime: str = field(default_factory=lambda: os.environ.get("EFCIL_RUNTIME", "auto"))
    device: str = field(default_factory=lambda: os.environ.get("EFCIL_DEVICE", "cpu"))
    cors_origins: list[str] = field(
        default_factory=lambda: _parse_origins(os.environ.get("EFCIL_CORS_ORIGINS", ""))
    )
    web_dist: Path | None = field(
        default_factory=lambda: (
            Path(os.environ["EFCIL_WEB_DIST"]) if os.environ.get("EFCIL_WEB_DIST") else None
        )
    )


settings = Settings()

