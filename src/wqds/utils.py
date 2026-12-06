from __future__ import annotations
from pathlib import Path
import json, random, yaml
import numpy as np


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def ensure_dirs(cfg: dict) -> dict[str, Path]:
    root = Path(cfg["project"]["output_dir"])
    paths = {k: root / k for k in ["tables", "figures", "models", "predictions"]}
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def write_json(obj, path: str | Path) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
