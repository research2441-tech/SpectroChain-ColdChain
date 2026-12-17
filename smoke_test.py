"""Fast self-checks (about 20 s). Run with:  python smoke_test.py"""

import numpy as np

from calibration import OpticalCalibration
from config import Config
from features import integrated_area, peak_position
from hash_chain import HashChain
from ledger_simulator import simulate, train_predictor
from preprocessing import baseline_correct, snv
from spectral_simulator import intensity_model, label_readings, spectrum, wavelength_axis
from thermal_classifier import softmax
from urgency_priority import check_weights, priority, urgency


def test_equations():
    cfg = Config()
    rng = np.random.default_rng(0)
    wl = wavelength_axis(cfg)
    # Eq. (1) monotone decrease with temperature
    assert np.all(np.diff(intensity_model([2, 4, 8, 15], cfg)) < 0)
    # Eq. (2) removes a known linear background
    clean = spectrum(5.0, wl, cfg, rng) * 0
    bg = 0.03 + 0.02 * (wl - wl[0]) / (wl[-1] - wl[0])
    assert np.allclose(baseline_correct(wl, clean + bg), 0, atol=1e-9)
    # Eq. (3) zero mean, unit SD
    s = snv(rng.normal(size=(3, wl.size)))
    assert np.allclose(s.mean(axis=1), 0) and np.allclose(s.std(axis=1), 1)
    # Eq. (4) area of a constant 1 over 490-560 nm equals 70
    assert abs(integrated_area(wl, np.ones((1, wl.size)), 490, 560)[0] - 70) < 1e-6
    # Eq. (5) rows sum to one
    assert np.allclose(softmax(rng.normal(size=(4, 3))).sum(axis=1), 1)
    # Eqs. (6)-(9)
    check_weights(cfg)
    u = urgency(np.array([[0, 0, 1], [1, 0, 0]]), [120, 0], [10, 0], cfg)
    assert np.isclose(u[0], 1.0) and np.isclose(u[1], 0.0)
    assert np.isclose(priority(1, 1, 1, cfg), 1.0)
    print("equations ok")


def test_calibration_and_labels():
    cfg = Config()
    rng = np.random.default_rng(1)
    wl = wavelength_axis(cfg)
    temps = np.repeat([2, 5, 8, 11, 15], 5).astype(float)
    sp = np.vstack([spectrum(t, wl, cfg, rng) for t in temps])
    s_c = baseline_correct(wl, sp)
    cal = OpticalCalibration().fit(temps, s_c.max(axis=1), peak_position(wl, s_c))
    err = np.abs(cal.predict(s_c.max(axis=1), peak_position(wl, s_c)) - temps)
    assert err.mean() < 1.5, err.mean()
    lab = label_readings(np.array([5, 9, 9, 13, 5] + [9] * 20), cfg)
    assert lab[0] == 0 and lab[1] == 1 and lab[3] == 2 and lab[-1] == 2
    print(f"calibration ok (mean |error| {err.mean():.2f} C)")


def test_hash_chain():
    ch = HashChain()
    for i in range(5):
        ch.append({"i": i, "t": 4.0 + i})
    assert ch.verify() == (True, None)
    ch.records[2]["t"] = 99
    assert ch.verify() == (False, 2)
    print("hash chain ok")


def test_ledger():
    cfg = Config()
    cfg.ledger.duration_s = 30.0
    pool = np.array([0.2, 0.3, 0.4, 0.5])
    pred = train_predictor(cfg, pool, seed=5)
    res = {c: simulate(c, cfg, pool, 3, predictor=pred) for c in "ABCD"}
    assert all(r["throughput_tps"] > 0 for r in res.values())
    assert res["C"]["alert_delay_ms"] < res["A"]["alert_delay_ms"]
    print("ledger ok", {c: round(r["alert_delay_ms"], 1) for c, r in res.items()})


if __name__ == "__main__":
    test_equations()
    test_calibration_and_labels()
    test_hash_chain()
    test_ledger()
    print("all smoke tests passed")
