# CADET: Combined Attention and Deep Auto-Encoder with GloVe Embedding Features for Automated Essay Grading Performance

![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg) ![License](https://img.shields.io/badge/license-MIT-green.svg)

**CADET** implements the *Combined Attention and Deep Auto-Encoder model with GloVe Embedding features for Automated Essay Grading Performance*. The repository operationalises prompt-aware data pipelines, hybrid attention/auto-encoder regressors, and reproducible evaluation routines targeting the ASAP benchmark and related educational assessment corpora.

## Abstract / Research Overview

Automated essay scoring (AES) demands architectures that encode long-form discourse, contextual metadata, and heterogeneous scoring rubrics. CADET realises a Combined Attention and Deep Auto-Encoder pipeline augmented with GloVe embeddings, stratified prompt sampling, mixed-precision optimisation, and quadratic weighted kappa (QWK) monitoring. The toolkit emphasises transferability across prompts and supports rapid ablation through a curated notebook archive.

## Methodology & Architecture

- **Data Interface** — `src.data` exposes an `EssayDataset` class that integrates contextual features, prompt metadata, and optional GloVe embeddings for downstream attention modules.
- **Model Backbone** — `src.models` provides a hybrid attention and deep auto-encoder regressor capable of fusing transformer and static embedding channels while supporting staged unfreezing for progressive fine-tuning.
- **Optimisation Loop** — `src.training.Trainer` offers gradient accumulation, automatic mixed precision, and on-the-fly QWK computation suitable for leaderboard replication.
- **Configuration** — YAML-driven experiment specifications (`configs/default.yaml`) capture hyper-parameters, dataset pointers, and reproducibility knobs.

## Experimental Setup

The default experiment follows the ASAP prompt 1–8 configuration with essay texts stored at `data/raw/asap_train.csv`. Essays are truncated to 512 tokens, contextual embeddings are paired with pre-trained GloVe vectors, and fused features drive the Combined Attention and Deep Auto-Encoder regressor. The trainer executes 3 epochs of fine-tuning with AdamW (`lr = 3e-5`, `weight_decay = 0.01`), linear warm-up (10%), and gradient accumulation of 1. Evaluation reports mean squared error and QWK at every epoch.

## Installation

Create a Python 3.10+ environment and install dependencies:

```bash
pip install -r requirements.txt
```

## Usage

1. **Prepare data** — Place the ASAP training CSV at `data/raw/asap_train.csv` (see `data/README.md`).
2. **Configure run** — Adjust hyper-parameters in `configs/default.yaml`.
3. **Train** — Execute the baseline script:

```bash
python scripts/train_model.py --config configs/default.yaml
```

4. **Evaluate/Analyse** — Inspect checkpoints under `outputs/baseline` and explore core notebooks in `notebooks/`.

## Ablation Studies

All historical and exploratory notebooks reside in `notebooks/ablations/` to preserve replicability:

- `essay_scoring_v{4..7}.ipynb` — Progressive architectural refinements predating the v8 release.
- `learning_lab*.ipynb`, `learning_lab_glove_data*.ipynb` — Learning Lab experiments exploring GloVe and curriculum strategies.
- `main_*_variant*.ipynb`, `exploratory_notebook.ipynb` — Early prototyping runs.
- `kaggle/` — Prompt-specific Kaggle submissions (`asapp{1..8}.ipynb`, `asap_full.ipynb`).
- `kaggle_graph/` — Metric visualisations (`main-notebook-asap-dataset-graph*.ipynb`) and historical training curves.
- `os_*.ipynb` — Out-of-sample and cross-prompt stress tests.

## Folder Structure

```text
assets/
  histories/
configs/
data/
docs/
notebooks/
  ablations/
scripts/
src/
tests/
```

- `assets/` — Persisted figures and serialized training curves that contextualise reported metrics.
- `configs/` — Versioned experiment descriptors; modify `default.yaml` to replicate or extend studies.
- `data/` — Placeholder for raw and processed corpora (see `data/README.md` for acquisition notes).
- `docs/` — Working papers, literature reviews, and meeting notes supporting the research narrative.
- `notebooks/` — Curated interactive analyses; ablation notebooks are archived under `ablations/`.
- `scripts/` — Command-line automation for training, evaluation, and preprocessing.
- `src/` — Importable Python package implementing dataset ingestion, attention/auto-encoder modules, and optimisation loops.
- `tests/` — Lightweight sanity checks guarding reproducibility-critical utilities.

## Dependencies & Environment

Key libraries include PyTorch, Transformers, pandas, NumPy, scikit-learn, and PyYAML. Mixed-precision training is automatically enabled when CUDA is available. Reproduce experiments by seeding with `seed: 1337` and logging environment metadata (e.g., GPU model, driver). For rigorous tracking, integrate with Weights & Biases or MLflow by extending `Trainer.save_checkpoint`.

## Reproducibility & Tracking

- Deterministic seeding across NumPy and PyTorch.
- Stratified K-fold splits aligning with ASAP evaluation.
- Quadratic weighted kappa monitoring with $\mathrm{QWK} = 1 - \frac{\sum_{i,j} w_{ij} O_{ij}}{\sum_{i,j} w_{ij} E_{ij}}$ to match leaderboard scoring.
- Configuration captured in version-controlled YAML.
- Checkpoints and training histories stored under `outputs/` (git-ignored) and `assets/histories/`.
- Notebooks retain execution order to document exploratory reasoning.

## Citation

```bibtex
@software{cadet2025,
  author  = {CADET Contributors},
  title   = {{CADET}: Combined Attention and Deep Auto-Encoder with GloVe Embedding Features for Automated Essay Grading Performance},
  year    = {2025},
  url     = {https://github.com/<org>/cadet}
}
```

## Contribution Guidelines

1. Fork the repository and create a feature branch.
2. Add or update experiment configs in `configs/` for new studies.
3. Document methodological changes in `docs/` and reference supporting notebooks.
4. Run the unit tests with `pytest` and include relevant ablation notebooks under `notebooks/ablations/`.
5. Submit a pull request citing impacted prompts or score ranges.

## License

CADET is released under the MIT License (see `LICENSE`).
