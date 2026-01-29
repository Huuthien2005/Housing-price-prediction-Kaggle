from __future__ import annotations

from pathlib import Path
import json

COLUMNS_PATH = Path("models/train_columns.json")


def save_train_columns(columns: list[str], path: Path = COLUMNS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(columns, indent=2))


def load_train_columns(path: Path = COLUMNS_PATH) -> list[str]:
    return json.loads(path.read_text())
