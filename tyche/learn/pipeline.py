"""Feedback-driven retraining with held-out validation and model versioning (see trainer.py for the safeguards)."""
from __future__ import annotations

import copy
import pickle
from typing import Callable

import numpy as np
import torch

from ..config import DATA_DIR, Settings
from ..features import assemble_features, net_input
from ..models import nets
from ..physics.estimators import DiceMarkov, fit_markov
from ..storage import Store
from . import synthetic_data as sd
from . import trainer as tr
from .evaluation import classification_report
from .registry import Registry

Log = Callable[[str], None]


def _real_sets(store: Store, mode: str):
    rows = store.trials(mode, labeled=True, source=None)
    sets = {"train": [], "val": [], "test": []}
    for r in rows:
        raw, crops = store.load_arrays(r["uid"])
        sets[r["split"]].append(dict(uid=r["uid"], raw=raw, crops=crops, y=int(r["label"]), bounce=bool(r["bounce"]), at_rest=bool(r["at_rest"])))
    return sets


def _seq(trials: list[dict], mode: str) -> list[dict]:
    return [dict(x=net_input(assemble_features(t["raw"], mode, t["bounce"]), mode), y=t["y"], rest=None) for t in trials]


def _replay(mode: str, n: int, log: Log) -> list[dict]:
    """Synthetic replay samples (older knowledge) mixed into every fine-tuning run."""
    for f in sorted((DATA_DIR / "synth_cache").glob(f"{mode}_*.pkl")):
        trn, _ = pickle.load(open(f, "rb"))
        return trn[:n]
    log("no synthetic cache found: simulating a small replay set")
    return sd.make_sequences("coin" if mode == "coin" else "die", n, seed=4242, log=log)


def retrain(store: Store, reg: Registry, cfg: Settings, mode: str, epochs: int = 8, use_ewc: bool = True, ewc_lambda: float = 100.0,
            replay_ratio: float = 2.0, log: Log = print, stop: Callable[[], bool] | None = None) -> dict:
    """Fine-tune GRU, TCN and MotionMLP (and the FrameCNN, Markov prior) on confirmed real trials.
    A candidate replaces the active version only if its negative log-likelihood on held-out real experiments is lower."""
    sets = _real_sets(store, mode)
    n_tr, n_va = len(sets["train"]), len(sets["val"])
    if n_tr < cfg.retrain_min_trials:
        raise ValueError(f"only {n_tr} confirmed training experiments for '{mode}' (minimum {cfg.retrain_min_trials})")
    if n_va < 3:
        raise ValueError(f"only {n_va} confirmed validation experiments; at least 3 are needed to compare versions")
    dev = "cuda" if cfg.device == "cuda" and torch.cuda.is_available() else "cpu"
    K = nets.n_outcomes(mode)
    report: dict = dict(mode=mode, n_train=n_tr, n_val=n_va, models={})
    replay = _replay(mode, int(replay_ratio * n_tr) + 20, log)
    seq_real_tr, seq_real_va = _seq(sets["train"], mode), _seq(sets["val"], mode)
    seq_replay = sd.to_seq_data(replay, mode)
    train = seq_real_tr * 3 + seq_replay                         # real data up-weighted, synthetic as replay
    for kind in ("gru", "tcn"):
        name = f"{kind}_{mode}"
        ck = reg.load(name)
        if ck is None:
            log(f"{name}: no active version, skipped"); continue
        active = nets.build(kind, mode); active.load_state_dict(ck["state"])
        cand = copy.deepcopy(active)
        ewc = None
        if use_ewc:
            batches = [tr.collate(seq_replay[i:i + 32], dev) for i in range(0, min(len(seq_replay), 256), 32)]
            ewc = tr.EWC(cand, batches, lambda m, b: tr.seq_loss(m, b)[1], dev)
        log(f"{name}: fine-tuning on {n_tr} real + {len(seq_replay)} replay experiments (EWC {'on' if use_ewc else 'off'})")
        tr.train_sequence(cand, train, seq_real_va, dev, epochs=epochs, lr=5e-4, ewc=ewc, ewc_lambda=ewc_lambda, log=log, stop=stop)
        nll_old, nll_new = tr.eval_sequence_nll(active, seq_real_va, dev), tr.eval_sequence_nll(cand, seq_real_va, dev)
        promote = nll_new < nll_old - 1e-3
        rep_new = classification_report(*tr.prefix_probs(cand, seq_real_va, None, dev), n_cls=K)
        ver = reg.save_torch(name, cand, dict(kind=kind, mode=mode), dict(trained_on="synthetic + real", parent=reg.active(name), n_real_train=n_tr,
                             n_real_val=n_va, val_nll_parent=nll_old, val_nll=nll_new, eval_real_val=rep_new, promoted=promote), activate=promote)
        store.log_run(name, ver, reg.active(name) if not promote else ck and reg.meta(name, ver).get("parent"), promote, n_tr, n_va,
                      dict(nll_old=nll_old, nll_new=nll_new, acc_new=rep_new.get("accuracy")), "")
        log(f"{name}: validation NLL {nll_old:.4f} -> {nll_new:.4f}  => {'PROMOTED as ' + ver if promote else 'kept previous version (candidate saved as ' + ver + ')'}")
        report["models"][name] = dict(version=ver, promoted=promote, nll_old=nll_old, nll_new=nll_new)
    # Markov prior (dice): maximum likelihood on real experiments
    if mode == "dice":
        def samples(ts):
            out = []
            for t in ts:
                r = t["raw"]
                if r.probs is None or len(r) < 6:
                    continue
                p0 = r.probs[-3:, :6].mean(0); p0 /= p0.sum()
                from ..physics.estimators import estimate_remaining_time
                out.append((p0, estimate_remaining_time(r)["rem"], t["y"]))
            return out
        s_tr, s_va = samples(sets["train"]), samples(sets["val"])
        if len(s_tr) >= 5 and s_va:
            fit, _ = fit_markov(s_tr)
            old = DiceMarkov.from_dict(reg.load("markov_dice")) if reg.load("markov_dice") else DiceMarkov()
            ll = lambda mk: float(np.mean([np.log(max(mk.predict(p, r)[y], 1e-6)) for p, r, y in s_va]))
            promote = ll(fit) > ll(old) + 1e-3
            ver = reg.save_json("markov_dice", fit.to_dict(), dict(trained_on="real", loglik_val=ll(fit), loglik_parent=ll(old)), activate=promote)
            log(f"markov_dice: validation log-likelihood {ll(old):.4f} -> {ll(fit):.4f}  => {'PROMOTED' if promote else 'kept previous'}")
            report["models"]["markov_dice"] = dict(version=ver, promoted=promote)
    # FrameCNN on the final frames of experiments that ended at rest (label = visible face)
    fr_name = f"frame_{mode}"
    ck = reg.load(fr_name)
    rest_tr = [t for t in sets["train"] if t["at_rest"] and len(t["crops"]) >= 3]
    rest_va = [t for t in sets["val"] if t["at_rest"] and len(t["crops"]) >= 3]
    if ck is not None and len(rest_tr) >= 4 and rest_va:
        active = nets.build("frame", mode); active.load_state_dict(ck["state"])
        cand = copy.deepcopy(active)
        xr = np.concatenate([t["crops"][-6:] for t in rest_tr]); yr = np.concatenate([[t["y"]] * len(t["crops"][-6:]) for t in rest_tr]).astype(np.int64)
        xv = np.concatenate([t["crops"][-6:] for t in rest_va]); yv = np.concatenate([[t["y"]] * len(t["crops"][-6:]) for t in rest_va]).astype(np.int64)
        log(f"{fr_name}: fine-tuning on {len(xr)} real crops mixed 50/50 with synthetic glyphs")
        tr.train_frame_cnn(cand, sd.frame_batch_fn(mode), (xv, yv), dev, steps=150, lr=5e-4, log=log, real=(xr, yr))
        a_old, a_new = tr.frame_accuracy(active, (xv, yv), dev), tr.frame_accuracy(cand, (xv, yv), dev)
        promote = a_new > a_old + 1e-9
        ver = reg.save_torch(fr_name, cand, dict(kind="frame", mode=mode), dict(trained_on="synthetic glyphs + real crops", val_acc=a_new, val_acc_parent=a_old,
                             promoted=promote), activate=promote)
        store.log_run(fr_name, ver, None, promote, len(xr), len(xv), dict(acc_old=a_old, acc_new=a_new), "")
        log(f"{fr_name}: real-crop validation accuracy {a_old:.3f} -> {a_new:.3f}  => {'PROMOTED' if promote else 'kept previous'}")
        report["models"][fr_name] = dict(version=ver, promoted=promote, acc_old=a_old, acc_new=a_new)
    return report
