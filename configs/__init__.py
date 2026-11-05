"""Configuration helpers for OsuMania4K-CriticFormer."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default_config.yaml"


def _deep_update(base: dict, override: Mapping[str, Any]) -> dict:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), dict):
            out[key] = _deep_update(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path | None = None, overrides: Mapping[str, Any] | None = None) -> dict:
    """Load the YAML config and optionally apply a nested override mapping."""
    path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    config = deepcopy(config)
    config["_config_path"] = str(path.resolve())
    config["_project_root"] = str(PROJECT_ROOT)
    if overrides:
        config = _deep_update(config, overrides)
    return config


def save_config(config: Mapping[str, Any], path: str | Path) -> None:
    payload = {k: v for k, v in config.items() if not str(k).startswith("_")}
    with Path(path).open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle, sort_keys=False, allow_unicode=True)
