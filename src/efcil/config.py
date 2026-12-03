from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml

_ENV_PATTERN = re.compile(r"\$\{env:([^,}]+)(?:,([^}]*))?\}")


def _resolve_value(val: Any) -> Any:
    if isinstance(val, str):
        if val.strip() == "???":
            raise ValueError(
                "Phát hiện giá trị '???' chưa điền trong file cấu hình YAML. "
                "Vui lòng cập nhật đúng siêu tham số trước khi chạy."
            )

        def repl(match: re.Match[str]) -> str:
            var_name = match.group(1).strip()
            default = match.group(2) if match.group(2) is not None else ""
            return os.environ.get(var_name, default)

        return _ENV_PATTERN.sub(repl, val)
    if isinstance(val, dict):
        return {k: _resolve_value(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_resolve_value(x) for x in val]
    return val


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_configs(paths: list[str | Path], overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        merged = deep_merge(merged, data)
    if overrides:
        merged = deep_merge(merged, overrides)
    return _resolve_value(merged)

