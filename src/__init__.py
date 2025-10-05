"""CADET: Combined Attention and Deep Auto-Encoder with GloVe Embedding Features.

This package exposes modular components for research on automated essay scoring.
It implements dataset handling, hybrid attention/auto-encoder regressors, and reproducible
training utilities to support rigorous experimentation across prompts and domains.
"""

__all__ = [
    "config",
    "data",
    "models",
    "training",
    "utils",
]
