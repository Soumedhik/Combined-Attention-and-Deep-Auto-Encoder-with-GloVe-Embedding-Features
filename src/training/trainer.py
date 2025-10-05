"""Modular training loop for essay scoring regressors.

Encapsulates AMP training, gradient accumulation, and multi-metric evaluation to
match leaderboard-grade experimentation protocols.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ..utils.metrics import compute_quadratic_weighted_kappa


@dataclass
class TrainerState:
    """Serializable snapshot of training progress."""

    epoch: int
    global_step: int
    best_score: float


class Trainer:
    """Lightweight training harness for neural essay scoring models."""

    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        device: Optional[torch.device] = None,
        mixed_precision: bool = False,
        gradient_accumulation_steps: int = 1,
        score_bounds: Optional[Dict[str, int]] = None,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.mixed_precision = mixed_precision and torch.cuda.is_available()
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.mixed_precision)
        self.gradient_accumulation_steps = max(1, gradient_accumulation_steps)
        self.score_bounds = score_bounds or {"min": 0, "max": 12}
        self.state = TrainerState(epoch=0, global_step=0, best_score=float("-inf"))

    def train_epoch(self, dataloader: DataLoader) -> float:
        """Run one training epoch and return the average loss."""

        self.model.train()
        running_loss = 0.0
        progress = tqdm(dataloader, desc="Training", leave=False)
        self.optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(progress, start=1):
            inputs = {k: v.to(self.device) for k, v in batch.items() if k not in {"score", "metadata", "prompt_id"}}
            targets = batch["score"].to(self.device)

            with torch.cuda.amp.autocast(enabled=self.mixed_precision):
                predictions = self.model(**inputs)
                loss = torch.nn.functional.mse_loss(predictions, targets)

            loss = loss / self.gradient_accumulation_steps
            if self.mixed_precision:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            if step % self.gradient_accumulation_steps == 0:
                if self.mixed_precision:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()
                self.optimizer.zero_grad(set_to_none=True)
                self.state.global_step += 1

            running_loss += loss.item() * self.gradient_accumulation_steps
            progress.set_postfix({"loss": running_loss / step})

        self.state.epoch += 1
        average_loss = running_loss / len(dataloader)
        return average_loss

    @torch.no_grad()
    def evaluate(self, dataloader: DataLoader) -> Dict[str, float]:
        """Evaluate the model on a validation set."""

        self.model.eval()
        losses = []
        preds, targets = [], []
        for batch in tqdm(dataloader, desc="Validation", leave=False):
            inputs = {k: v.to(self.device) for k, v in batch.items() if k not in {"score", "metadata", "prompt_id"}}
            target = batch["score"].to(self.device)
            with torch.cuda.amp.autocast(enabled=self.mixed_precision):
                prediction = self.model(**inputs)
                loss = torch.nn.functional.mse_loss(prediction, target)
            losses.append(loss.item())
            preds.extend(prediction.detach().cpu().tolist())
            targets.extend(target.detach().cpu().tolist())

        rescaled_preds = self._rescale_from_unit_interval(preds)
        rescaled_targets = self._rescale_from_unit_interval(targets)
        qwk = compute_quadratic_weighted_kappa(
            rescaled_preds,
            rescaled_targets,
            min_score=self.score_bounds["min"],
            max_score=self.score_bounds["max"],
        )
        return {"loss": float(sum(losses) / max(len(losses), 1)), "qwk": qwk}

    def save_checkpoint(self, output_dir: Path, metrics: Dict[str, float]) -> None:
        """Persist model weights and optimizer state for reproducibility."""

        output_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict() if self.scheduler else None,
            "trainer_state": self.state,
            "metrics": metrics,
        }
        torch.save(checkpoint, output_dir / "checkpoint.pt")
        if metrics.get("qwk", float("-inf")) > self.state.best_score:
            self.state.best_score = metrics["qwk"]
            torch.save(self.model.state_dict(), output_dir / "best_model.pt")

    def _rescale_from_unit_interval(self, values):
        min_score = self.score_bounds["min"]
        max_score = self.score_bounds["max"]
        span = max(max_score - min_score, 1)
        return [min_score + v * span for v in values]
