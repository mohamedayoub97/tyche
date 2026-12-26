"""Controlled training utilities: sequence/summary/frame trainers, replay, EWC and the stacking fit.

Continual-learning safeguards (never "online per-frame" updates):
 * fine-tuning always mixes new confirmed trials with replayed older/synthetic samples (Rolnick et al. 2019),
 * an optional EWC quadratic penalty  L = L_new + (lambda/2) sum_i F_i (theta_i - theta*_i)^2  (Kirkpatrick et al. 2017;
   see De Lange et al. 2021 for the survey),
 * the candidate is only promoted if it does not do worse on held-out *experiments* (pipeline.py).
"""
from __future__ import annotations

import copy
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.nets import Stacker

Log = Callable[[str], None]


# ------------------------------------------------------------------ sequence models (GRU / TCN)
def collate(batch: list[dict], device) -> dict:
    T = max(len(b["x"]) for b in batch)
    D = batch[0]["x"].shape[1]
    x = torch.zeros(len(batch), T, D)
    rest = torch.full((len(batch), T), float("nan"))
    mask = torch.zeros(len(batch), T)
    for i, b in enumerate(batch):
        n = len(b["x"])
        x[i, :n] = torch.from_numpy(b["x"])
        mask[i, :n] = 1
        if b.get("rest") is not None:
            rest[i, :n] = torch.from_numpy(np.asarray(b["rest"], np.float32))
    y = torch.tensor([b["y"] for b in batch])
    return dict(x=x.to(device), y=y.to(device), rest=rest.to(device), mask=mask.to(device))


def seq_loss(model, b, rest_weight: float = 0.2):
    logits, rest = model(b["x"])
    K = logits.shape[-1]
    ce = F.cross_entropy(logits.reshape(-1, K), b["y"][:, None].expand(-1, logits.shape[1]).reshape(-1), reduction="none")
    ce = (ce.view_as(b["mask"]) * b["mask"]).sum() / b["mask"].sum()
    ok = torch.isfinite(b["rest"]) & (b["mask"] > 0)
    rl = F.smooth_l1_loss(rest[ok], b["rest"][ok].clamp(0, 3)) if ok.any() else torch.zeros((), device=ce.device)
    return ce + rest_weight * rl, ce


@torch.no_grad()
def predict_prefix(model, x: np.ndarray, device="cpu") -> tuple[np.ndarray, float]:
    """Probabilities and remaining-time estimate at the LAST frame of a (possibly truncated) sequence."""
    model.eval()
    t = torch.from_numpy(x)[None].to(device)
    logits, rest = model(t)
    return F.softmax(logits[0, -1], -1).cpu().numpy(), float(rest[0, -1])


class EWC:
    """Diagonal Fisher information + parameter anchor (Kirkpatrick et al. 2017, eq. 3)."""
    def __init__(self, model: nn.Module, batches: list[dict], loss_fn, device):
        self.anchor = {n: p.detach().clone() for n, p in model.named_parameters()}
        self.fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters()}
        model.eval()
        for b in batches:
            model.zero_grad()
            loss = loss_fn(model, b)
            loss.backward()
            for n, p in model.named_parameters():
                if p.grad is not None:
                    self.fisher[n] += p.grad.detach() ** 2 / len(batches)
        model.zero_grad()

    def penalty(self, model: nn.Module, lam: float) -> torch.Tensor:
        s = 0.0
        for n, p in model.named_parameters():
            s = s + (self.fisher[n] * (p - self.anchor[n]) ** 2).sum()
        return 0.5 * lam * s

    def state(self) -> dict:
        return dict(anchor=self.anchor, fisher=self.fisher)

    @classmethod
    def from_state(cls, st: dict) -> "EWC":
        o = cls.__new__(cls)
        o.anchor, o.fisher = st["anchor"], st["fisher"]
        return o


def train_sequence(model, train: list[dict], val: list[dict], device="cpu", epochs=12, lr=2e-3, bs=32, ewc: EWC | None = None,
                   ewc_lambda: float = 100.0, log: Log = print, seed: int = 0, stop: Callable[[], bool] | None = None) -> dict:
    g = torch.Generator().manual_seed(seed)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    best, best_state, hist = float("inf"), copy.deepcopy(model.state_dict()), []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(train), generator=g).tolist()
        tl, nb = 0.0, 0
        for i in range(0, len(perm), bs):
            b = collate([train[j] for j in perm[i:i + bs]], device)
            loss, ce = seq_loss(model, b)
            if ewc is not None:
                loss = loss + ewc.penalty(model, ewc_lambda)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += float(ce.detach()); nb += 1
        sched.step()
        vn = eval_sequence_nll(model, val, device) if val else tl / max(nb, 1)
        hist.append(dict(epoch=ep + 1, train_ce=tl / max(nb, 1), val_nll=vn))
        log(f"epoch {ep + 1}/{epochs}  train CE {tl / max(nb, 1):.4f}  val NLL {vn:.4f}")
        if vn < best:
            best, best_state = vn, copy.deepcopy(model.state_dict())
        if stop and stop():
            log("stopped by user")
            break
    model.load_state_dict(best_state)
    return dict(history=hist, best_val_nll=best)


@torch.no_grad()
def eval_sequence_nll(model, data: list[dict], device="cpu") -> float:
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(data), 64):
        b = collate(data[i:i + 64], device)
        logits, _ = model(b["x"])
        K = logits.shape[-1]
        ce = F.cross_entropy(logits.reshape(-1, K), b["y"][:, None].expand(-1, logits.shape[1]).reshape(-1), reduction="none").view_as(b["mask"])
        tot += float((ce * b["mask"]).sum()); n += float(b["mask"].sum())
    return tot / max(n, 1)


def prefix_probs(model, data: list[dict], frac: float | None, device="cpu") -> tuple[np.ndarray, np.ndarray]:
    """Probabilities at the last frame of each sequence, optionally truncated to a fraction of its length."""
    P, Y = [], []
    for d in data:
        n = len(d["x"]) if frac is None else max(4, int(len(d["x"]) * frac))
        p, _ = predict_prefix(model, d["x"][:n], device)
        P.append(p); Y.append(d["y"])
    return np.array(P), np.array(Y)


# ------------------------------------------------------------------ MotionMLP (summary vectors)
def train_summary(model, train: list[dict], val: list[dict], device="cpu", epochs=60, lr=2e-3, bs=64, ewc: EWC | None = None,
                  ewc_lambda: float = 100.0, log: Log = print, seed: int = 0) -> dict:
    torch.manual_seed(seed)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    X = torch.tensor(np.array([d["x"] for d in train]))
    Y = torch.tensor([d["y"] for d in train])
    R = torch.tensor([d.get("rest", np.nan) for d in train], dtype=torch.float32)
    Xv = torch.tensor(np.array([d["x"] for d in val])) if val else None
    Yv = torch.tensor([d["y"] for d in val]) if val else None
    best, best_state, hist = float("inf"), copy.deepcopy(model.state_dict()), []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X))
        tl, nb = 0.0, 0
        for i in range(0, len(X), bs):
            ix = perm[i:i + bs]
            lg, rs = model(X[ix])
            ce = F.cross_entropy(lg, Y[ix])
            ok = torch.isfinite(R[ix])
            loss = ce + (0.2 * F.smooth_l1_loss(rs[ok], R[ix][ok].clamp(0, 3)) if ok.any() else 0)
            if ewc is not None:
                loss = loss + ewc.penalty(model, ewc_lambda)
            opt.zero_grad(); loss.backward(); opt.step()
            tl += float(ce.detach()); nb += 1
        sched.step()
        if Xv is not None:
            model.eval()
            with torch.no_grad():
                vn = float(F.cross_entropy(model(Xv)[0], Yv))
        else:
            vn = tl / max(nb, 1)
        hist.append(dict(epoch=ep + 1, train_ce=tl / max(nb, 1), val_nll=vn))
        if (ep + 1) % 10 == 0 or ep == 0:
            log(f"epoch {ep + 1}/{epochs}  train CE {tl / max(nb, 1):.4f}  val NLL {vn:.4f}")
        if vn < best:
            best, best_state = vn, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return dict(history=hist, best_val_nll=best)


@torch.no_grad()
def summary_probs(model, X: np.ndarray, device="cpu") -> np.ndarray:
    model.eval()
    return F.softmax(model(torch.from_numpy(np.asarray(X, np.float32)).to(device))[0], -1).cpu().numpy()


# ------------------------------------------------------------------ FrameCNN
def train_frame_cnn(model, make_batch: Callable[[int, np.random.Generator], tuple], val: tuple, device="cpu", steps=400, bs=64,
                    lr=2e-3, log: Log = print, seed: int = 0, aux_weight: float = 0.5, real: tuple | None = None) -> dict:
    """`make_batch(bs, rng) -> (x uint8 (B,64,64), y int, aspect float)`; `real` optional (x, y) crops of confirmed trials
    that are mixed 50/50 into each batch (replay of synthetic glyphs + real data)."""
    rng = np.random.default_rng(seed)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    hist = []
    for s in range(steps):
        model.train()
        x, y, a = make_batch(bs, rng)
        aux = torch.ones(len(y))
        if real is not None and len(real[0]) > 0:
            k = bs // 2
            ri = rng.integers(0, len(real[0]), k)
            rx = real[0][ri]
            ry = real[1][ri]
            x = np.concatenate([x[:bs - k], rx]); y = np.concatenate([y[:bs - k], ry]); a = np.concatenate([a[:bs - k], np.zeros(k)])
            aux = torch.cat([torch.ones(bs - k), torch.zeros(k)])
        xt = torch.from_numpy(x).float().div(255)[:, None].to(device)
        lg, asp = model(xt)
        loss = F.cross_entropy(lg, torch.from_numpy(y).long().to(device)) + aux_weight * (aux.to(device) * (asp - torch.from_numpy(a).float().to(device)) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if (s + 1) % max(steps // 8, 1) == 0:
            acc = frame_accuracy(model, val, device)
            hist.append(dict(step=s + 1, loss=float(loss), val_acc=acc))
            log(f"step {s + 1}/{steps}  loss {float(loss):.4f}  val acc {acc:.3f}")
    return dict(history=hist)


@torch.no_grad()
def frame_probs(model, x: np.ndarray, device="cpu", bs: int = 256) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        xt = torch.from_numpy(x[i:i + bs]).float().div(255)[:, None].to(device)
        out.append(F.softmax(model(xt)[0], -1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.n_cls))


def frame_accuracy(model, val: tuple, device="cpu") -> float:
    p = frame_probs(model, val[0], device)
    return float((p.argmax(1) == val[1]).mean())


# ------------------------------------------------------------------ stacking
def fit_stacker(logp: np.ndarray, y: np.ndarray, steps: int = 300) -> tuple[Stacker, dict]:
    """logp: (N, C, K) log-probabilities of C components. Minimises NLL of the pooled, temperature-scaled distribution."""
    lp = torch.from_numpy(logp).float()
    yt = torch.from_numpy(y).long()
    st = Stacker(lp.shape[1])
    with torch.no_grad():
        before = float(F.nll_loss(st(lp), yt))
    opt = torch.optim.Adam(st.parameters(), lr=0.05)
    for _ in range(steps):
        loss = F.nll_loss(st(lp), yt)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        after = float(F.nll_loss(st(lp), yt))
    return st, dict(nll_before=before, nll_after=after, weights=F.softmax(st.logit_w, 0).tolist(), temperature=float(torch.exp(st.log_t)))
