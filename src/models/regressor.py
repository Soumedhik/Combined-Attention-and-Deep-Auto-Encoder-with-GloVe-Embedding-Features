"""Transformer-based regression head for holistic essay scoring.

Implements a lightweight pooling strategy on top of a pre-trained language model
backbone, exposing hooks for prompt-specific adaptation and uncertainty estimates.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn
from transformers import AutoConfig, AutoModel


class EssayRegressor(nn.Module):
    """Neural regressor for essay quality prediction.

    The architecture adopts a frozen or fine-tunable transformer encoder followed by
    mean-pooled token representations and a single linear layer to regress holistic
    quality scores.
    """

    def __init__(
        self,
        model_name: str = "microsoft/deberta-v3-base",
        dropout: float = 0.1,
        freeze_backbone: bool = False,
    ) -> None:
        super().__init__()
        config = AutoConfig.from_pretrained(
            model_name,
            num_labels=1,
            problem_type="regression",
        )
        self.backbone = AutoModel.from_pretrained(model_name, config=config)
        self.dropout = nn.Dropout(dropout)
        self.regressor = nn.Linear(self.backbone.config.hidden_size, 1)

        if freeze_backbone:
            self.freeze_backbone()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            return_dict=True,
        )
        sequence_output = outputs.last_hidden_state
        mask = attention_mask.unsqueeze(-1)
        masked_sum = (sequence_output * mask).sum(dim=1)
        mask_sum = mask.sum(dim=1).clamp(min=1)
        pooled = masked_sum / mask_sum
        pooled = self.dropout(pooled)
        score = self.regressor(pooled).squeeze(-1)
        return score

    def freeze_backbone(self) -> None:
        """Disable gradient updates for the transformer encoder."""

        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self, proportion: float = 1.0) -> None:
        """Enable gradients for a configurable proportion of encoder layers."""

        if not 0 < proportion <= 1:
            raise ValueError("proportion must be in (0, 1].")

        encoder = getattr(self.backbone, "encoder", None)
        if encoder is None:
            encoder = getattr(self.backbone, "deberta", None)
            if encoder is not None:
                encoder = getattr(encoder, "encoder", None)

        if encoder is None or not hasattr(encoder, "layer"):
            raise AttributeError("Unable to locate encoder layers for unfreezing on the selected backbone.")

        layers = list(encoder.layer)
        cutoff = max(1, int(len(layers) * proportion))
        for layer in layers[-cutoff:]:
            for param in layer.parameters():
                param.requires_grad = True
