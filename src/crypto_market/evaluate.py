from __future__ import annotations

from pathlib import Path


def read_metrics(path: str | Path) -> str:
    path = Path(path)
    if not path.exists():
        return f"Metrics file not found: {path}"
    return path.read_text(encoding="utf-8")
