"""Patient graph construction utilities."""

from typing import Tuple

import numpy as np
import torch


def cosine_similarity_matrix(x: torch.Tensor) -> torch.Tensor:
    # x: [N, D]
    x_norm = torch.nn.functional.normalize(x, dim=1)
    return x_norm @ x_norm.T


def build_knn_graph(x: torch.Tensor, k: int) -> torch.Tensor:
    """Build a symmetric kNN adjacency matrix (dense) with self-loops.

    Returns A_hat (row-normalized) for GraphConv.
    """
    with torch.no_grad():
        sim = cosine_similarity_matrix(x)
        n = sim.shape[0]
        k = min(k, max(1, n - 1))
        # Exclude self for neighbor selection.
        sim.fill_diagonal_(-1.0)
        _, nn_idx = torch.topk(sim, k=k, dim=1)
        adj = torch.zeros((n, n), dtype=torch.float32, device=x.device)
        row_idx = torch.arange(n, device=x.device).unsqueeze(1).expand_as(nn_idx)
        adj[row_idx, nn_idx] = 1.0
        # Symmetrize and add self-loops.
        adj = torch.maximum(adj, adj.T)
        adj.fill_diagonal_(1.0)
        # Row-normalize.
        deg = adj.sum(dim=1, keepdim=True).clamp_min(1.0)
        adj = adj / deg
    return adj


def to_numpy_indices(idx: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(idx.astype(np.int64))
