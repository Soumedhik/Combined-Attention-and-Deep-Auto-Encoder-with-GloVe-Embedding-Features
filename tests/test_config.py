"""Unit tests for configuration loading utilities."""

from pathlib import Path

from src.config import load_experiment_config


def test_load_default_config():
    config_path = Path("configs/default.yaml")
    cfg = load_experiment_config(config_path)
    assert cfg.model["name"].startswith("microsoft"), "Model name should be a Hugging Face identifier"
    assert cfg.training["epochs"] == 3
