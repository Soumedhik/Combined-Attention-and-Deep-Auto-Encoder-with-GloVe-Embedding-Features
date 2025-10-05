# Source Modules

This package contains the reusable research code underpinning the CADET (Combined Attention and Deep Auto-Encoder with GloVe Embedding Features for Automated Essay Grading Performance) experiments. Modules are organised as follows:

- `config.py` — YAML-driven experiment configuration loader for reproducible hyper-parameter management.
- `data/` — Dataset abstractions that pair contextual tokenisation with GloVe feature integration for ASAP and related benchmarks.
- `models/` — Hybrid attention plus deep auto-encoder regression heads and architectural variants for neural essay scoring.
- `training/` — Lightweight training harness with mixed-precision and QWK evaluation.
- `utils/` — Metric implementations and ancillary helpers shared across experiments.

Import the package via `import src` or `from src.data import EssayDataset` to embed the research pipeline in new experiments or notebooks.
