"""Experiment configuration utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass
class ExperimentConfig:
    """Lightweight dataclass representation of an experiment configuration."""

    raw: Dict[str, Any]

    def __getattr__(self, item: str) -> Any:
        try:
            return self.raw[item]
        except KeyError as exc:  # pragma: no cover - passthrough
            raise AttributeError(f"Config has no attribute '{item}'") from exc


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    """Load a YAML experiment configuration into a typed wrapper."""

    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file '{config_path}' could not be found.")
    with config_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError("Configuration root must be a mapping")
    return ExperimentConfig(raw=data)
