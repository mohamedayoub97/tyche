"""Pre-train every network on SYNTHETIC physics data and register the weights (resumable, one stage per call).

    python -m scripts.pretrain --mode coin --stage sim|gru|tcn|motion|frame|stack [--coin 400 --dice 400 --val 80]

Metrics stored in the registry are measured on a simulated hold-out set: they describe performance on simulation only.
Real performance is measured only from confirmed trials (Performance page)."""
from __future__ import annotations

import argparse
import pickle

import numpy as np
import torch

from tyche.config import BOUNCE_SIGMA, DATA_DIR, ensure_dirs
from tyche.features import assemble_features, net_input
from tyche.learn import synthetic_data as sd
from tyche.learn import trainer as tr
from tyche.learn.evaluation import classification_report
from tyche.learn.registry import Registry
from tyche.models import nets
from tyche.physics.estimators import coin_posterior, fit_markov, fit_parabola


def load_model(reg, kind, mode):
    m = nets.build(kind, mode)
    m.load_state_dict(reg.load(f"{kind}_{mode}")["state"])
    return m.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="coin")
    ap.add_argument("--stage", required=True)
    ap.add_argument("--coin", type=int, default=400)
    ap.add_argument("--dice", type=int, default=400)
    ap.add_argument("--val", type=int, default=80)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--frame-steps", type=int, default=400)
    a = ap.parse_args()
    ensure_dirs()
    reg = Registry()
    cache = DATA_DIR / "synth_cache"; cache.mkdir(exist_ok=True, parents=True)
    log = lambda s: print(s, flush=True)
    torch.manual_seed(0)
    mode = a.mode
    kind = "coin" if mode == "coin" else "die"
    n_tr = a.coin if mode == "coin" else a.dice
    K = nets.n_outcomes(mode)
    f = cache / f"{mode}_{n_tr}_{a.val}.pkl"
    if a.stage == "sim":
        trn = sd.make_sequences(kind, n_tr, seed=1, log=log)
        val = sd.make_sequences(kind, a.val, seed=999, log=log)
        pickle.dump((trn, val), open(f, "wb"))
        return
    trn, val = pickle.load(open(f, "rb"))
    meta_base = dict(trained_on="synthetic", n_train=len(trn), n_val=len(val), mode=mode)
    seq_tr, seq_va = sd.to_seq_data(trn, mode), sd.to_seq_data(val, mode)
    if a.stage in ("gru", "tcn"):
        m = nets.build(a.stage, mode)
        hist = tr.train_sequence(m, seq_tr, seq_va, epochs=a.epochs, log=log)
        rep = {f"cut{int(fr * 100) if fr else 100}": classification_report(*tr.prefix_probs(m, seq_va, fr), n_cls=K) for fr in (0.4, 0.7, None)}
        reg.save_torch(f"{a.stage}_{mode}", m, dict(kind=a.stage, mode=mode), dict(meta_base, eval_synthetic_holdout=rep, best_val_nll=hist["best_val_nll"]), activate=True)
        log(f"[{mode}] {a.stage}: acc@40% {rep['cut40']['accuracy']:.3f}  acc@70% {rep['cut70']['accuracy']:.3f}  acc@100% {rep['cut100']['accuracy']:.3f}")
    elif a.stage == "motion":
        fs = cache / f"{mode}_summ_{n_tr}_{a.val}.pkl"
        if fs.exists():
            su_tr, su_va = pickle.load(open(fs, "rb"))
        else:
            su_tr = sd.to_summary_data(trn, mode, cuts=2 if mode == "coin" else 4, seed=5, log=log)
            su_va = sd.to_summary_data(val, mode, cuts=2, seed=6, log=log)
            pickle.dump((su_tr, su_va), open(fs, "wb"))
        mm = nets.build("motion", mode)
        tr.train_summary(mm, su_tr, su_va, epochs=80, log=log)
        P = tr.summary_probs(mm, np.array([d["x"] for d in su_va]))
        rep = classification_report(P, np.array([d["y"] for d in su_va]), n_cls=K)
        reg.save_torch(f"motion_{mode}", mm, dict(kind="motion", mode=mode), dict(meta_base, eval_synthetic_holdout={"mixed_cuts": rep}), activate=True)
        log(f"[{mode}] motion MLP accuracy {rep['accuracy']:.3f} NLL {rep['nll']:.3f}")
    elif a.stage == "frame":
        fc = nets.build("frame", mode)
        mk = sd.frame_batch_fn(mode)
        vx, vy, _ = mk(400, np.random.default_rng(777))
        tr.train_frame_cnn(fc, mk, (vx, vy), steps=a.frame_steps, log=log)
        rep = classification_report(tr.frame_probs(fc, vx), vy, n_cls=fc.n_cls)
        reg.save_torch(f"frame_{mode}", fc, dict(kind="frame", mode=mode), dict(meta_base, trained_on="synthetic glyph renders", eval_synthetic_holdout={"glyph": rep}), activate=True)
        log(f"[{mode}] FrameCNN synthetic-glyph accuracy {rep['accuracy']:.3f}")
    elif a.stage == "stack":
        gru, tcn, mm = load_model(reg, "gru", mode), load_model(reg, "tcn", mode), load_model(reg, "motion", mode)
        rng = np.random.default_rng(11)
        mkv = None
        if mode == "dice":
            samples = []
            for t in val:
                c = max(8, int(0.7 * len(t["raw"]))); r = t["raw"].prefix(c)
                p0 = r.probs[-3:, :6].mean(0); samples.append((p0 / p0.sum(), float(t["t_end"] - r.t[-1]), t["y"]))
            mkv, ll = fit_markov(samples)
            reg.save_json("markov_dice", mkv.to_dict(), dict(meta_base, loglik=ll), activate=True)
            log(f"[dice] Markov prior {mkv.to_dict()}  mean loglik {ll:.3f}")
        rows, ys = [], []
        for t in val:
            for frac in (0.5, 0.7, 0.9):
                c = max(8, int(frac * len(t["raw"]))); r = t["raw"].prefix(c)
                x = net_input(assemble_features(r, mode, t["bounce"]), mode)
                ps = [tr.predict_prefix(gru, x)[0], tr.predict_prefix(tcn, x)[0], tr.summary_probs(mm, sd.summary_at(r, mode, t["bounce"], rng=rng)[None])[0]]
                if mode == "coin":
                    pf = fit_parabola(r.t, r.y, r.quality, None, rng=rng)
                    ph = coin_posterior(r, pf["T_land"], BOUNCE_SIGMA if t["bounce"] else 0.0)["p_heads"] if pf.get("ok") else 0.5
                    ps.insert(0, np.array([ph, 1 - ph]))
                else:
                    from tyche.physics.estimators import estimate_remaining_time
                    p0 = r.probs[-3:, :6].mean(0)
                    ps.insert(0, mkv.predict(p0 / p0.sum(), estimate_remaining_time(r)["rem"]))
                rows.append(np.log(np.clip(np.array(ps), 1e-6, 1))); ys.append(t["y"])
        st, info = tr.fit_stacker(np.array(rows), np.array(ys))
        names = ["physics" if mode == "coin" else "markov", "gru", "tcn", "motion"]
        reg.save_json(f"stack_{mode}", dict(components=names, logit_w=st.logit_w.tolist(), log_t=st.log_t.tolist()), dict(meta_base, stack_info=info), activate=True)
        log(f"[{mode}] stacker weights {dict(zip(names, np.round(info['weights'], 3)))} T={info['temperature']:.2f} NLL {info['nll_before']:.3f}->{info['nll_after']:.3f}")


if __name__ == "__main__":
    main()
