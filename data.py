"""Data loading and preprocessing."""

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch


@dataclass
class ModalData:
    x_by_modal: Dict[str, torch.Tensor]
    y: torch.Tensor
    feature_names: Dict[str, List[str]]


LABEL_COL = "LABEL"


def load_modal_feature_dict(npy_path: str) -> Dict[str, List[str]]:
    modal_dict = np.load(npy_path, allow_pickle=True).item()
    # Ensure lists for deterministic ordering.
    return {k: list(v) for k, v in modal_dict.items()}


def load_csv_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if LABEL_COL not in df.columns:
        raise ValueError(f"Missing label column: {LABEL_COL}")
    return df


def build_modal_tensors(df: pd.DataFrame, modal_features: Dict[str, List[str]]) -> ModalData:
    x_by_modal: Dict[str, torch.Tensor] = {}
    for modal, cols in modal_features.items():
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns for modal '{modal}': {missing[:5]}")
        x = df[cols].to_numpy(dtype=np.float32)
        x_by_modal[modal] = torch.from_numpy(x)
    y_raw = df[LABEL_COL].to_numpy(dtype=np.int64)
    # 将标签映射到从0开始的连续整数 (PyTorch CrossEntropyLoss 要求)
    unique_labels = np.unique(y_raw)
    label_map = {label: idx for idx, label in enumerate(unique_labels)}
    y_mapped = np.array([label_map[label] for label in y_raw], dtype=np.int64)
    y = torch.from_numpy(y_mapped)
    return ModalData(x_by_modal=x_by_modal, y=y, feature_names=modal_features)


def train_val_test_split(n: int, train_ratio: float, val_ratio: float, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if n <= 0:
        raise ValueError("n must be > 0")
    if not (0.0 < train_ratio < 1.0):
        raise ValueError("train_ratio must be in (0, 1)")
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError("val_ratio must be in [0, 1)")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be < 1")
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    if n_train == 0 or n_val == 0:
        raise ValueError("train/val split results in empty set, adjust ratios or n")
    train_idx = idx[:n_train]
    val_idx = idx[n_train:n_train + n_val]
    test_idx = idx[n_train + n_val:]
    return train_idx, val_idx, test_idx


def kfold_split(n: int, k: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    if k < 2:
        raise ValueError("k must be >= 2")
    if n < k:
        raise ValueError("k must be <= n")
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    folds = np.array_split(idx, k)
    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in range(k):
        val_idx = folds[i]
        train_idx = np.concatenate([f for j, f in enumerate(folds) if j != i])
        splits.append((train_idx, val_idx))
    return splits
