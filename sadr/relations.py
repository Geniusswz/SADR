"""Backbone-independent input module, B x C x N convention. No segmentation or auxiliary heads."""

import torch
from torch import nn
from torch.nn import functional as F


def mlp(c, d=64):
    return nn.Sequential(
        nn.Conv1d(c, 32, 1, bias=False),
        nn.BatchNorm1d(32),
        nn.LeakyReLU(0.2),
        nn.Conv1d(32, d, 1),
    )


def nearest(p, k=8):
    with torch.no_grad():
        q = p.transpose(1, 2).contiguous()
        out = []
        for i in range(0, q.shape[1], 512):
            b = q[:, i : i + 512]
            dist = torch.cdist(b, q)
            idx = torch.arange(len(b[0]), device=q.device)
            dist[:, idx, idx + i] = float("inf")
            out.append(dist.topk(k, largest=False).indices)
        return torch.cat(out, 1)


def gather(v, j):
    return v.transpose(1, 2)[
        torch.arange(len(v), device=v.device)[:, None, None], j
    ].permute(0, 3, 1, 2)


class Relations(nn.Module):
    def __init__(self):
        super().__init__()
        self.R = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(4, 32, 1, bias=False),
                nn.BatchNorm2d(32),
                nn.LeakyReLU(0.2),
                nn.Conv2d(32, 64, 1),
            )
            for _ in range(2)
        )
        self.V = nn.ModuleList([nn.Conv1d(4, 64, 1), nn.Conv1d(64, 64, 1)])

    def forward(self, x, j):
        rel = gather(x, j) - x.unsqueeze(-1)
        a = self.R[0](rel).softmax(-1)
        mid = (a * gather(self.V[0](x), j)).sum(-1)
        return mid + (self.R[1](rel).softmax(-1) * gather(self.V[1](mid), j)).sum(-1)


def loss(logits, y, eps=1e-7):
    prob = logits.softmax(1)[:, 1]
    ratio = (2 * (prob * y).sum(1) + eps) / (prob.sum(1) + y.sum(1) + eps)
    return F.cross_entropy(logits, y.long()) + 1 - ratio.mean()
