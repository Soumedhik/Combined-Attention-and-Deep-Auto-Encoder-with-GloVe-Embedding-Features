"""CLI entry point for training the CADET essay scoring regressor."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from src.config import load_experiment_config
from src.data.dataset import EssayDataset, stratified_split
from src.models.regressor import EssayRegressor
from src.training.trainer import Trainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the CADET essay regressor.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to the experiment configuration YAML file.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_experiment_config(args.config)

    torch.manual_seed(cfg.raw.get("seed", 1337))
    np.random.seed(cfg.raw.get("seed", 1337))

    data_cfg = cfg.raw["data"]
    model_cfg = cfg.raw["model"]
    train_cfg = cfg.raw["training"]
    eval_cfg = cfg.raw.get("evaluation", {})

    dataframe = pd.read_csv(data_cfg["train_csv"])
    tokenizer = AutoTokenizer.from_pretrained(model_cfg["name"])

    dataset = EssayDataset(
        dataframe=dataframe,
        tokenizer=tokenizer,
        text_column=data_cfg.get("text_column", "essay"),
        target_column=data_cfg.get("score_column", "score"),
        prompt_column=data_cfg.get("prompt_column", "prompt_id"),
        max_length=train_cfg.get("max_length", 512),
        score_scale=(eval_cfg.get("min_score", 0), eval_cfg.get("max_score", 12)),
    )

    stratifier = stratified_split(
        dataframe,
        n_splits=train_cfg.get("n_splits", 5),
        prompt_column=data_cfg.get("prompt_column", "prompt_id"),
        score_column=data_cfg.get("score_column", "score"),
        random_state=cfg.raw.get("seed", 1337),
    )
    train_idx, val_idx = next(stratifier)

    train_dataset = Subset(dataset, train_idx)
    val_dataset = Subset(dataset, val_idx)

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_cfg.get("batch_size", 8),
        shuffle=True,
        num_workers=train_cfg.get("num_workers", 4),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=train_cfg.get("eval_batch_size", 16),
        shuffle=False,
        num_workers=train_cfg.get("num_workers", 4),
    )

    model = EssayRegressor(
        model_name=model_cfg["name"],
        dropout=model_cfg.get("dropout", 0.1),
        freeze_backbone=model_cfg.get("freeze_backbone", False),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.get("lr", 3e-5),
        weight_decay=train_cfg.get("weight_decay", 0.01),
    )

    num_training_steps = len(train_loader) * train_cfg.get("epochs", 3)
    num_warmup_steps = int(num_training_steps * train_cfg.get("warmup_ratio", 0.1))
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        mixed_precision=train_cfg.get("mixed_precision", True),
        gradient_accumulation_steps=train_cfg.get("grad_accum", 1),
        score_bounds={
            "min": eval_cfg.get("min_score", 0),
            "max": eval_cfg.get("max_score", 12),
        },
    )

    output_dir = Path(train_cfg.get("output_dir", "outputs/default"))

    for _ in range(train_cfg.get("epochs", 3)):
        trainer.train_epoch(train_loader)
        metrics = trainer.evaluate(val_loader)
        trainer.save_checkpoint(output_dir, metrics)
        print(f"Epoch {trainer.state.epoch} | Loss: {metrics['loss']:.4f} | QWK: {metrics['qwk']:.4f}")


if __name__ == "__main__":
    main()
