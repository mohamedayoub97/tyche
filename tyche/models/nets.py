"""The neural networks. Four cooperating learners plus a stacking layer (see engine.py):

A. FrameCNN      per-frame crop -> face/state probabilities (+ silhouette aspect regression head).
B. TemporalGRU   GRU over the causal frame sequence (Cho et al. 2014; Hochreiter & Schmidhuber 1997; Alahi et al. 2016
                 use the same recurrent sequence-prediction idea for trajectories) -> outcome logits + time-to-rest.
   TemporalTCN   dilated causal temporal CNN (Bai et al. 2018), an independent second temporal learner.
C. MotionMLP     kinematic/physics summary (ballistic fit, spin posterior, decay of motion) -> outcome logits + time-to-rest.
D. Stacking      learned log-linear pooling + temperature scaling (Guo et al. 2017) with ensemble-disagreement as
                 epistemic uncertainty (Lakshminarayanan et al. 2017).
All temporal networks are causal and supervised at every prefix, so the same weights answer for a clip that was cut early.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import COIN_COLS, DICE_COLS, SUMMARY_DIM


def block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.MaxPool2d(2))


class FrameCNN(nn.Module):
    def __init__(self, n_cls: int, width: int = 16):
        super().__init__()
        self.n_cls = n_cls
        self.features = nn.Sequential(block(1, width), block(width, 2 * width), block(2 * width, 4 * width), block(4 * width, 6 * width))
        self.drop = nn.Dropout(0.2)
        self.cls = nn.Linear(6 * width, n_cls)
        self.aspect = nn.Linear(6 * width, 1)

    def forward(self, x):                       # x: (B,1,64,64) in [0,1]
        h = F.adaptive_avg_pool2d(self.features(x), 1).flatten(1)
        h = self.drop(h)
        return self.cls(h), torch.sigmoid(self.aspect(h)).squeeze(1)


class TemporalGRU(nn.Module):
    def __init__(self, d_in: int, n_cls: int, hid: int = 96):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU())
        self.rnn = nn.GRU(64, hid, num_layers=2, batch_first=True, dropout=0.1)
        self.cls = nn.Linear(hid, n_cls)
        self.rest = nn.Linear(hid, 1)

    def forward(self, x):                       # (B,T,D) -> (B,T,K), (B,T)
        h, _ = self.rnn(self.inp(x))
        return self.cls(h), F.softplus(self.rest(h)).squeeze(-1)


class _CausalBlock(nn.Module):
    def __init__(self, ch, dil):
        super().__init__()
        self.pad = 2 * dil
        self.c1 = nn.Conv1d(ch, ch, 3, dilation=dil)
        self.c2 = nn.Conv1d(ch, ch, 3, dilation=dil)
        self.norm = nn.GroupNorm(4, ch)

    def forward(self, x):
        h = F.relu(self.c1(F.pad(x, (self.pad, 0))))
        h = self.c2(F.pad(h, (self.pad, 0)))
        return F.relu(self.norm(h) + x)


class TemporalTCN(nn.Module):
    def __init__(self, d_in: int, n_cls: int, ch: int = 64, dilations=(1, 2, 4, 8, 16)):
        super().__init__()
        self.inp = nn.Conv1d(d_in, ch, 1)
        self.blocks = nn.Sequential(*[_CausalBlock(ch, d) for d in dilations])
        self.cls = nn.Conv1d(ch, n_cls, 1)
        self.rest = nn.Conv1d(ch, 1, 1)

    def forward(self, x):
        h = self.blocks(self.inp(x.transpose(1, 2)))
        return self.cls(h).transpose(1, 2), F.softplus(self.rest(h)).squeeze(1)


class MotionMLP(nn.Module):
    def __init__(self, d_in: int = SUMMARY_DIM, n_cls: int = 2, hid: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hid), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hid, hid), nn.ReLU())
        self.cls = nn.Linear(hid, n_cls)
        self.rest = nn.Linear(hid, 1)

    def forward(self, x):
        h = self.net(x)
        return self.cls(h), F.softplus(self.rest(h)).squeeze(-1)


def seq_dim(mode: str) -> int:
    return len(COIN_COLS if mode == "coin" else DICE_COLS)


def n_outcomes(mode: str) -> int:
    return 2 if mode == "coin" else 6


def build(kind: str, mode: str):
    """Factory: kind in {frame, gru, tcn, motion}."""
    if kind == "frame":
        return FrameCNN(3 if mode == "coin" else 7)
    if kind == "gru":
        return TemporalGRU(seq_dim(mode), n_outcomes(mode))
    if kind == "tcn":
        return TemporalTCN(seq_dim(mode), n_outcomes(mode))
    if kind == "motion":
        return MotionMLP(SUMMARY_DIM, n_outcomes(mode))
    raise ValueError(kind)


class Stacker(nn.Module):
    """Log-linear pooling of component probabilities, then temperature scaling."""
    def __init__(self, n_comp: int):
        super().__init__()
        self.logit_w = nn.Parameter(torch.zeros(n_comp))
        self.log_t = nn.Parameter(torch.zeros(1))

    def forward(self, logp: torch.Tensor, gate: torch.Tensor | None = None):   # logp: (B,C,K)
        w = F.softmax(self.logit_w, 0)[None, :, None]
        if gate is not None:
            w = w * gate[..., None]
            w = w / w.sum(1, keepdim=True).clamp_min(1e-9)
        return F.log_softmax((w * logp).sum(1) / torch.exp(self.log_t), -1)
