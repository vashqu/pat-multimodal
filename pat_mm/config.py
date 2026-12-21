"""YAML config loading with `extends:` inheritance and deep merge."""
from __future__ import annotations
import copy
from pathlib import Path
from typing import Any
import yaml
from .paths import CONFIGS


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    if p.exists():
        return p
    q = CONFIGS / p
    if q.exists():
        return q
    q = CONFIGS / f"{p}.yaml"
    if q.exists():
        return q
    raise FileNotFoundError(f"config not found: {path}")


def load_config(path: str | Path = "experiment.yaml", overrides: dict | None = None) -> dict[str, Any]:
    """Load a YAML config. `extends: other.yaml` is merged underneath the file's own keys."""
    p = _resolve(path)
    cfg = yaml.safe_load(p.read_text()) or {}
    parent = cfg.pop("extends", None)
    if parent:
        cfg = deep_merge(load_config(parent), cfg)
    if overrides:
        cfg = deep_merge(cfg, overrides)
    return cfg


def load_features(path: str | Path = "features.yaml") -> dict[str, Any]:
    return load_config(path)
