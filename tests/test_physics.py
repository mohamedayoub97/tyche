import numpy as np
from tyche.config import FRAME_H, G
from tyche.physics.estimators import DiceMarkov, coin_posterior, estimate_remaining_time, fit_markov, fit_parabola
from tyche.physics.rigid import make_coin, qrot, random_toss, simulate
from tyche.synth import observe, sample_trial


def test_quaternion_rotation_is_orthonormal():
    rng = np.random.default_rng(0)
    c = random_toss(make_coin(), rng, False)
    R = qrot(c["q0"])
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)


def test_free_flight_matches_ballistics_and_conserves_angular_momentum():
    body = make_coin()
    rng = np.random.default_rng(1)
    c = random_toss(body, rng, False)
    tr = simulate(body, c["p0"], c["v0"], c["q0"], c["wb0"], caught_z=c["caught_z"])
    t_expected = 2 * c["v0"][2] / G
    assert abs(tr.t[-1] - t_expected) < 5e-3
    L0 = qrot(tr.quat[0]) @ (body.inertia * tr.wb[0])
    L1 = qrot(tr.quat[-1]) @ (body.inertia * tr.wb[-1])
    assert np.linalg.norm(L1 - L0) / np.linalg.norm(L0) < 1e-3          # Euler's equations: |L| and direction preserved


def test_die_comes_to_rest_on_a_face():
    rng = np.random.default_rng(2)
    n_ok = 0
    for _ in range(4):
        s = sample_trial("die", rng)
        if s is not None:
            n_ok += 1
            assert 0 <= s[1].outcome <= 5 and s[1].bounces >= 1
    assert n_ok >= 3


def test_parabola_fit_recovers_scale_from_gravity():
    scale = 1500.0
    t = np.linspace(0, 0.4, 40)
    v0 = 3.0
    y = (500 - (v0 * t - 0.5 * G * t ** 2) * scale) / FRAME_H
    pf = fit_parabola(t, y, np.ones_like(t), None)
    assert pf["ok"] and abs(pf["scale_px_per_m"] - scale) / scale < 0.02
    assert abs(pf["T_land_mean"] - 2 * v0 / G) < 0.01


def test_markov_is_stochastic_and_rest_is_identity():
    mk = DiceMarkov()
    assert np.allclose(mk.matrix().sum(1), 1)
    p0 = np.eye(6)[2]
    assert np.allclose(mk.predict(p0, 0.0), p0)
    assert abs(mk.predict(p0, 5.0).sum() - 1) < 1e-9


def test_markov_fit_prefers_persistent_dice_when_data_say_so():
    samples = [(np.eye(6)[i % 6], 0.3, i % 6) for i in range(30)]       # outcome always equals the face seen
    mk, _ = fit_markov(samples)
    assert mk.p_stay >= 0.5


def test_coin_posterior_is_better_than_chance_on_simulated_observations():
    rng = np.random.default_rng(7)
    hits, n = 0, 0
    while n < 14:
        s = sample_trial("coin", rng, bounce=False)
        if s is None:
            continue
        body, tr, _ = s
        raw = observe("coin", body, tr, rng, fps=480, kappa=3.0)
        r = raw.prefix(max(8, int(len(raw) * 0.55)))
        pf = fit_parabola(r.t, r.y, r.quality, None, rng=rng)
        if pf["ok"]:
            p = coin_posterior(r, pf["T_land"], 0.0)["p_heads"]
            hits += (p > 0.5) == (tr.outcome == 0)
        n += 1
    assert hits / n >= 0.6


def test_posterior_is_flat_without_information():
    rng = np.random.default_rng(3)
    s = None
    while s is None:
        s = sample_trial("coin", rng, bounce=False)
    body, tr, _ = s
    raw = observe("coin", body, tr, rng, fps=30)                # far below the Nyquist rate for a coin
    r = raw.prefix(max(6, len(raw) // 2))
    pf = fit_parabola(r.t, r.y, r.quality, None, rng=rng)
    if pf["ok"]:
        post = coin_posterior(r, pf["T_land"], 0.0)
        assert 0.15 < post["p_heads"] < 0.85 or post["aliased"]


def test_remaining_time_zero_when_at_rest():
    from tyche.features import RawObs
    t = np.linspace(0, 1, 30)
    raw = RawObs(t, np.full(30, 0.5), np.full(30, 0.5), np.full(30, 0.03), np.ones(30), np.full(30, 0.5), np.ones(30))
    assert estimate_remaining_time(raw)["at_rest"]
