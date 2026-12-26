"""Evaluation metrics computed from real prediction/label arrays only."""
from __future__ import annotations

import time

import numpy as np


def ece_bins(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict]]:
    """Expected calibration error with equal-width confidence bins (Guo et al. 2017, eq. 3)."""
    conf = probs.max(1)
    pred = probs.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            gap = abs(acc[m].mean() - conf[m].mean())
            ece += m.mean() * gap
            rows.append(dict(lo=lo, hi=hi, n=int(m.sum()), acc=float(acc[m].mean()), conf=float(conf[m].mean())))
    return float(ece), rows


def classification_report(probs: np.ndarray, y: np.ndarray, n_cls: int | None = None) -> dict:
    probs = np.asarray(probs, float)
    y = np.asarray(y, int)
    K = n_cls or probs.shape[1]
    if len(y) == 0:
        return dict(n=0)
    pred = probs.argmax(1)
    cm = np.zeros((K, K), int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    tp = np.diag(cm).astype(float)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(K), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(K), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(K), where=(prec + rec) > 0)
    p_true = np.clip(probs[np.arange(len(y)), y], 1e-9, 1)
    onehot = np.eye(K)[y]
    ece, bins = ece_bins(probs, y)
    return dict(n=int(len(y)), accuracy=float((pred == y).mean()), precision=prec.tolist(), recall=rec.tolist(), f1=f1.tolist(),
                macro_f1=float(f1.mean()), confusion=cm.tolist(), nll=float(-np.log(p_true).mean()),
                brier=float(((probs - onehot) ** 2).sum(1).mean()), ece=ece, reliability=bins)


def measure_latency(fn, n: int = 20) -> dict:
    """Wall-clock latency of a callable, in milliseconds."""
    fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return dict(mean_ms=float(np.mean(ts)), p95_ms=float(np.percentile(ts, 95)), n=n)
