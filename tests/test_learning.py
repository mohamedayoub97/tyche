import numpy as np
import pytest

from tyche.config import Settings
from tyche.learn.evaluation import classification_report, ece_bins
from tyche.learn.registry import Registry
from tyche.storage import Store, split_of


def test_report_matches_hand_computation():
    P = np.array([[.9, .1], [.8, .2], [.3, .7], [.4, .6]])
    y = np.array([0, 1, 1, 1])
    r = classification_report(P, y)
    assert r["accuracy"] == 0.75 and r["confusion"] == [[1, 0], [1, 2]]
    assert abs(r["precision"][0] - 0.5) < 1e-9 and abs(r["recall"][1] - 2 / 3) < 1e-9
    assert 0 <= r["ece"] <= 1


def test_perfect_calibration_has_zero_ece():
    P = np.tile([0.5, 0.5], (100, 1)); y = np.r_[np.zeros(50), np.ones(50)].astype(int)
    assert ece_bins(P, y)[0] < 1e-9


def test_registry_versions_and_rollback(tmp_path):
    reg = Registry(tmp_path)
    v1 = reg.save_json("m", {"a": 1}, {"trained_on": "x"}, activate=True)
    v2 = reg.save_json("m", {"a": 2}, {"trained_on": "y"}, activate=False)
    assert reg.active("m") == v1 and reg.load("m")["a"] == 1
    reg.set_active("m", v2)
    assert reg.load("m")["a"] == 2
    reg.set_active("m", v1)
    assert reg.load("m")["a"] == 1 and len(reg.versions("m")) == 2


def test_split_is_deterministic_per_experiment():
    assert split_of("abc123") == split_of("abc123")
    counts = {s: 0 for s in ("train", "val", "test")}
    for i in range(1000):
        counts[split_of(f"id{i}")] += 1
    assert 600 < counts["train"] < 800 and counts["val"] > 90 and counts["test"] > 90


def _fake_trial(store, mode, rng, label, bounce=False):
    from tyche.synth import observe, sample_trial
    s = None
    while s is None:
        s = sample_trial("coin" if mode == "coin" else "die", rng, bounce=bounce)
    body, tr, _ = s
    raw = observe("coin" if mode == "coin" else "die", body, tr, rng, fps=120)
    uid = store.add_trial(mode, "test", raw, np.zeros((len(raw), 64, 64), np.uint8), bounce, None, False, "test-fixture")
    store.set_label(uid, tr.outcome, "user")
    return uid


def test_store_labels_and_counts(tmp_path):
    st = Store(tmp_path / "t.sqlite")
    rng = np.random.default_rng(0)
    uid = _fake_trial(st, "coin", rng, 0)
    assert st.counts()["coin"]["labeled"] == 1
    raw, crops = st.load_arrays(uid)
    assert len(raw) == len(crops)
    st.set_label(uid, None)
    assert st.counts()["coin"]["labeled"] == 0
    st.delete(uid)
    assert st.trials() == []


def test_retraining_keeps_previous_model_unless_validation_improves(tmp_path):
    """Mechanism test on simulator-generated fixture trials (labelled 'test-fixture'): runs the full controlled
    fine-tuning pipeline and checks versioning + promotion bookkeeping, not real-world accuracy."""
    import shutil
    from tyche.config import MODELS_DIR
    from tyche.learn import pipeline
    shutil.copytree(MODELS_DIR, tmp_path / "models")
    reg = Registry(tmp_path / "models")
    st = Store(tmp_path / "t.sqlite")
    rng = np.random.default_rng(5)
    for _ in range(40):
        _fake_trial(st, "coin", rng, 0)
    cfg = Settings(retrain_min_trials=6)
    n_tr = len(st.trials("coin", labeled=True, split="train"))
    assert n_tr >= 6
    before = {n: reg.active(n) for n in ("gru_coin", "tcn_coin")}
    rep = pipeline.retrain(st, reg, cfg, "coin", epochs=1, use_ewc=True, log=lambda s: None)
    for n in ("gru_coin", "tcn_coin"):
        info = rep["models"][n]
        assert len(reg.versions(n)) == 2                                # candidate saved as a new version
        assert reg.active(n) == (info["version"] if info["promoted"] else before[n])
        assert info["promoted"] == (info["nll_new"] < info["nll_old"] - 1e-3)
    assert len(st.runs()) >= 2


def test_retraining_refuses_without_enough_confirmed_trials(tmp_path):
    from tyche.learn import pipeline
    st = Store(tmp_path / "t2.sqlite")
    with pytest.raises(ValueError):
        pipeline.retrain(st, Registry(tmp_path / "m2"), Settings(), "coin", log=lambda s: None)
