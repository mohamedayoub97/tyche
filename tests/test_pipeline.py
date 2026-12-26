import cv2
import numpy as np

from tyche.config import Settings
from tyche.engine import Engine
from tyche.learn.registry import Registry
from tyche.synth_video import render_clip
from tyche.vision.tracker import Tracker, to_raw


def _track(path, mode="coin"):
    cap = cv2.VideoCapture(path); tk = Tracker(mode=mode); obs = []; i = 0
    fps = cap.get(cv2.CAP_PROP_FPS)
    while True:
        ok, f = cap.read()
        if not ok:
            break
        obs.append(tk.process(f, i / fps)); i += 1
    return obs


def test_tracker_follows_the_coin_in_a_truncated_video(tmp_path):
    p = str(tmp_path / "c.mp4")
    info = render_clip("coin", p, seed=5, fps=240, cut_frac=0.55, bounce=False)
    obs = _track(p)
    assert len(obs) == info["frames"] and sum(o.found for o in obs) > 0.9 * len(obs)


def test_engine_returns_normalised_prediction_with_honest_flags(tmp_path):
    p = str(tmp_path / "c.mp4")
    render_clip("coin", p, seed=5, fps=240, cut_frac=0.55, bounce=False)
    raw, crops = to_raw(_track(p))
    eng = Engine(Registry(), Settings(coin_view="side"))          # synthetic clip is a side-on view
    raw = raw.with_probs(eng.face_probs("coin", crops))
    pred = eng.analyze(raw, "coin", False)
    assert abs(sum(pred.probs) - 1) < 1e-6 and pred.classes == ["Heads", "Tails"]
    assert 5.0 < pred.diagnostics["scale_px_per_m"] < 1e5
    assert abs(pred.diagnostics["t_land"] - 0.4688) < 0.05           # landing time of the simulated toss, recovered from the clip
    assert len(eng.evolution(raw, "coin", False, 5)) >= 3


def test_too_few_frames_is_marked_uncertain():
    from tyche.features import RawObs
    t = np.arange(3) / 60
    raw = RawObs(t, np.zeros(3), np.zeros(3), np.full(3, 0.03), np.ones(3), np.full(3, 0.5), np.ones(3))
    pred = Engine(Registry(), Settings(coin_view="side")).analyze(raw, "coin", False)
    assert pred.uncertain and pred.confidence == 0.5


def test_dice_clip_end_to_end(tmp_path):
    p = str(tmp_path / "d.mp4")
    render_clip("die", p, seed=3, fps=120, cut_frac=1.0)
    raw, crops = to_raw(_track(p, "dice"))
    eng = Engine(Registry(), Settings())
    raw = raw.with_probs(eng.frame_evidence("dice", crops, raw.pips))
    pred = eng.analyze(raw, "dice", True)
    assert abs(sum(pred.probs) - 1) < 1e-6 and len(pred.probs) == 6
    assert pred.diagnostics["at_rest"] in (True, False)


def test_pip_counter_reads_rendered_faces():
    from tyche.synth import _PIPS
    from tyche.vision.tracker import count_pips
    for k in (1, 2, 3, 4, 5, 6):
        img = np.full((120, 120, 3), 90, np.uint8)
        cv2.rectangle(img, (20, 20), (100, 100), (205, 230, 235), -1)
        for px, py in _PIPS[k]:
            cv2.circle(img, (20 + int(px * 80), 20 + int(py * 80)), 7, (25, 25, 25), -1, cv2.LINE_AA)
        mask = np.zeros((120, 120), np.uint8); cv2.rectangle(mask, (20, 20), (100, 100), 255, -1)
        p, cnt, conf = count_pips(img, mask)
        assert cnt == k and p is not None and int(np.argmax(p)) == k - 1


def test_tracker_ignores_camera_shake_in_dice_clip(tmp_path):
    """A die on a plain background seen by a camera that translates: compensated speed stays small."""
    path = str(tmp_path / "shake.mp4")
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (540, 960))
    rng = np.random.default_rng(1)
    tex = (rng.normal(80, 25, (1200, 800)).clip(0, 255)).astype(np.uint8)
    tex = cv2.GaussianBlur(tex, (0, 0), 3)
    for i in range(60):
        ox, oy = int(30 * np.sin(i / 6)), int(25 * np.cos(i / 7))
        f = cv2.cvtColor(tex[100 + oy:1060 + oy, 100 + ox:640 + ox], cv2.COLOR_GRAY2BGR)
        cv2.rectangle(f, (250 - ox, 600 - oy), (310 - ox, 660 - oy), (200, 232, 236), -1)
        cv2.circle(f, (280 - ox, 630 - oy), 5, (20, 20, 20), -1)
        vw.write(f)
    vw.release()
    from tyche.features import speed_sizes_per_s
    cap = cv2.VideoCapture(path); tk = Tracker(mode="dice"); obs = []; i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        obs.append(tk.process(fr, i / 30)); i += 1
    raw, _ = to_raw(obs[1:])
    assert sum(o.found for o in obs) > 0.9 * len(obs)
    assert np.median(speed_sizes_per_s(raw)) < 1.5
