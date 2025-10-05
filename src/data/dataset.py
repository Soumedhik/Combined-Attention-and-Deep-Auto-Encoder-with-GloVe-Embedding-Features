"""Dataset abstractions for transformer-based essay scoring experiments.

This module encapsulates the data interface for the Automated Student Assessment Prize (ASAP)
benchmark, mirroring the preprocessing strategy adopted in prior neural automated essay
scoring literature. Essays are tokenized with a transformer tokenizer and paired with
holistic quality scores to facilitate direct regression training.

References
----------
* Shermis & Burstein (2013). *Handbook of Automated Essay Evaluation: Current Applications and New Directions.*
* Mathias & Bhattacharyya (2018). "ASAP++: Ensembling Deep Learning for Automated Essay Scoring".
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer


@dataclass
class EssayMetadata:
    """Container for contextual essay metadata used in multi-prompt evaluation.

    Attributes
    ----------
    prompt_id: int
        Identifier corresponding to the writing prompt.
    domain: Optional[str]
        Optional categorical domain assignment (e.g., narrative, persuasive).
    score_range: Tuple[int, int]
        Minimum and maximum attainable scores for the prompt.
    """

    prompt_id: int
    domain: Optional[str]
    score_range: Tuple[int, int]


class EssayDataset(Dataset):
    """Torch-compatible dataset for essay regression with contextual metadata.

    Parameters
    ----------
    dataframe:
        A pandas DataFrame containing essay texts and corresponding scores.
    tokenizer:
        A Hugging Face tokenizer aligned with the backbone model.
    text_column:
        Column name containing raw essay text.
    target_column:
        Column name containing ordinal or continuous essay scores.
    prompt_column:
        Column indicating the writing prompt; used for stratified splitting.
    metadata_column:
        Optional column containing serialized metadata dictionaries.
    max_length:
        Maximum token length for truncation.
    score_scale:
        Optional tuple to normalize scores to [0, 1]. When omitted, raw scores are used.
    device:
        Device string for on-the-fly tensor placement.
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        tokenizer: PreTrainedTokenizer,
        text_column: str = "essay",
        target_column: str = "score",
        prompt_column: str = "prompt_id",
        metadata_column: Optional[str] = None,
        max_length: int = 512,
        score_scale: Optional[Tuple[float, float]] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.dataframe = dataframe.reset_index(drop=True).copy()
        self.tokenizer = tokenizer
        self.text_column = text_column
        self.target_column = target_column
        self.prompt_column = prompt_column
        self.metadata_column = metadata_column
        self.max_length = max_length
        self.score_scale = score_scale
        self.device = device

        if score_scale is not None:
            min_score, max_score = score_scale
            span = max_score - min_score
            if span <= 0:
                raise ValueError("score_scale max must exceed min")
            self.dataframe["_scaled_score"] = (
                self.dataframe[target_column].astype(float) - min_score
            ) / span
        else:
            self.dataframe["_scaled_score"] = self.dataframe[target_column].astype(float)

    def __len__(self) -> int:  # pragma: no cover - trivial access
        return len(self.dataframe)

    def __getitem__(self, index: int) -> dict:
        row = self.dataframe.iloc[index]
        encoding = self.tokenizer(
            row[self.text_column],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        features = {k: v.squeeze(0) for k, v in encoding.items()}
        target = torch.tensor(row["_scaled_score"], dtype=torch.float32)
        if self.device is not None:
            features = {k: v.to(self.device) for k, v in features.items()}
            target = target.to(self.device)

        sample = {
            **features,
            "score": target,
            "prompt_id": int(row[self.prompt_column]) if self.prompt_column in row else -1,
        }
        if self.metadata_column and self.metadata_column in row and pd.notnull(row[self.metadata_column]):
            sample["metadata"] = row[self.metadata_column]
        return sample

    @property
    def prompts(self) -> np.ndarray:
        """Return the prompt identifiers for each essay sample."""

        if self.prompt_column not in self.dataframe.columns:
            raise KeyError(
                "Prompt column missing from dataframe; provide `prompt_column` during initialization."
            )
        return self.dataframe[self.prompt_column].to_numpy()


def stratified_split(
    dataframe: pd.DataFrame,
    n_splits: int = 5,
    prompt_column: str = "prompt_id",
    score_column: str = "score",
    random_state: int = 42,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Yield stratified train/validation indices balancing prompts and score bands.

    The procedure mirrors ASAP leaderboard evaluation protocols by stratifying jointly on
    prompt IDs and decile-binned scores to stabilise the score distribution across folds.
    """

    if prompt_column not in dataframe.columns:
        raise KeyError(f"Column '{prompt_column}' is required for stratification.")

    if score_column not in dataframe.columns:
        raise KeyError(f"Column '{score_column}' is required for stratification.")

    prompts = dataframe[prompt_column].astype(str)
    score_bins = pd.qcut(
        dataframe[score_column].rank(method="first"),
        q=min(10, dataframe.shape[0]),
        duplicates="drop",
        labels=False,
    ).astype(str)
    strat_labels = prompts + "_" + score_bins

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    yield from skf.split(dataframe.index, strat_labels)
