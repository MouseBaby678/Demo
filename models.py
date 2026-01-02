"""Model definitions: multimodal CNN encoder and simple GNN classifier."""

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


class ModalCNNEncoder(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 16, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=3, padding=1)
        self.proj = nn.Linear(32, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, F]
        x = x.unsqueeze(1)  # [N, 1, F]
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.adaptive_max_pool1d(x, 1).squeeze(-1)  # [N, 32]
        return self.proj(x)


class MultiModalCNN(nn.Module):
    def __init__(self, modal_dims: Dict[str, int], hidden_dim: int):
        super().__init__()
        self.modal_names: List[str] = list(modal_dims.keys())
        self.encoders = nn.ModuleDict(
            {m: ModalCNNEncoder(dim, hidden_dim) for m, dim in modal_dims.items()}
        )

    def forward(self, x_by_modal: Dict[str, torch.Tensor]) -> torch.Tensor:
        embeddings = []
        for m in self.modal_names:
            embeddings.append(self.encoders[m](x_by_modal[m]))
        return torch.cat(embeddings, dim=1)


class GraphConv(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.weight = nn.Linear(in_dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # adj is row-normalized
        return adj @ self.weight(x)


class GNNClassifier(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int, layers: int, dropout: float):
        super().__init__()
        self.layers = nn.ModuleList()
        if layers < 1:
            raise ValueError("layers must be >= 1")
        self.layers.append(GraphConv(in_dim, hidden_dim))
        for _ in range(layers - 1):
            self.layers.append(GraphConv(hidden_dim, hidden_dim))
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        for conv in self.layers:
            x = conv(x, adj)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.classifier(x)


class MultiModalGraphModel(nn.Module):
    def __init__(self, modal_dims: Dict[str, int], hidden_dim: int, gnn_hidden: int, num_classes: int, layers: int, dropout: float):
        super().__init__()
        self.encoder = MultiModalCNN(modal_dims, hidden_dim)
        self.gnn = GNNClassifier(len(modal_dims) * hidden_dim, gnn_hidden, num_classes, layers, dropout)

    def forward(self, x_by_modal: Dict[str, torch.Tensor], adj: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x_by_modal)
        return self.gnn(z, adj)

    def encode(self, x_by_modal: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.encoder(x_by_modal)
