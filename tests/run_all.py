from __future__ import annotations

import importlib.util
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    test_dir = Path(__file__).resolve().parent
    passed = 0
    for p in sorted(test_dir.glob("test_*.py")):
        spec = importlib.util.spec_from_file_location(p.stem, p)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for name, fn in inspect.getmembers(mod, inspect.isfunction):
            if name.startswith("test_"):
                fn()
                print(f"[PASS] {p.name}::{name}")
                passed += 1
    print(f"\nAll {passed} unit tests passed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

