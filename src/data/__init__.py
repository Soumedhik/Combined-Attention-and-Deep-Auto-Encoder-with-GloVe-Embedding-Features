"""Data access layer for CADET.

Provides dataset abstractions and preprocessing utilities aligned with
ASAP automated essay scoring benchmarks.
"""

from .dataset import EssayDataset, stratified_split

__all__ = ["EssayDataset", "stratified_split"]
