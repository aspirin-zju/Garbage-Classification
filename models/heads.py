"""分类头与余弦近邻投票。"""
import torch
from torch import nn
from torch.nn import functional as F
from utils.dataset import CLASSES


class Neighbors(nn.Module):
    def __init__(self, n, dim):
        super().__init__()
        self.register_buffer("vectors", torch.empty(n, dim))
        self.register_buffer("labels", torch.empty(n, dtype=torch.long))

    def forward(self, x):
        sim = F.normalize(x, dim=1) @ self.vectors.T
        ids = sim.topk(min(5, self.labels.numel()), dim=1).indices
        return F.one_hot(self.labels[ids], len(CLASSES)).float().sum(1)


def make_head(kind, dim, count=0):
    if kind == "mlp":
        return nn.Sequential(nn.Linear(dim, 256), nn.ReLU(), nn.Dropout(0.2),
                             nn.Linear(256, len(CLASSES)))
    if kind == "knn":
        return Neighbors(count, dim)
    return nn.Linear(dim, len(CLASSES))
