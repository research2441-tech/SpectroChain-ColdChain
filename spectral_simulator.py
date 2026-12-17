"""Synthetic fluorescence spectra for pharmaceutical shipments.

The generator stands in for the fibre-optic probe and spectrometer so that
the full pipeline can run without laboratory hardware. Real spectra can be
used instead by loading them into the same (wavelength, spectra, temperature,
shipment_id, minute) layout returned by `generate_dataset`.

Physical model
--------------
Emission intensity follows Eq. (1), I(T) = I0 exp(-k (T - T0)), and the
emission peak red-shifts linearly with temperature. Each spectrum is a
Gaussian band scaled by I(T) and a per-probe coupling gain, on top of a
sloping background B(lambda) and white detector noise.
"""

import numpy as np

from config import Config


SCENARIOS = ("normal", "gradual", "short_excursion", "prolonged", "sudden")


def wavelength_axis(cfg: Config) -> np.ndarray:
    s = cfg.sensor
    return np.linspace(s.wl_min_nm, s.wl_max_nm, s.n_pixels)


def intensity_model(temp_c, cfg: Config):
    """Eq. (1): fluorescence intensity at temperature T."""
    s = cfg.sensor
    return s.i0 * np.exp(-s.k * (np.asarray(temp_c) - s.t0))


def peak_model(temp_c, cfg: Config):
    s = cfg.sensor
    return s.peak_nm_at_t0 + s.peak_shift_nm_per_c * (np.asarray(temp_c) - s.t0)


def spectrum(temp_c: float, wl: np.ndarray, cfg: Config, rng, gain: float = 1.0):
    s = cfg.sensor
    sigma = s.fwhm_nm / 2.3548
    band = np.exp(-0.5 * ((wl - peak_model(temp_c, cfg)) / sigma) ** 2)
    slope = rng.uniform(0.0, s.baseline_max)
    offset = rng.uniform(0.0, s.baseline_max / 2)
    background = offset + slope * (wl - wl[0]) / (wl[-1] - wl[0])
    noise = rng.normal(0.0, s.noise_sd, wl.size)
    return gain * intensity_model(temp_c, cfg) * band + background + noise


def temperature_trace(scenario: str, n: int, rng, step_min: float = 2.0):
    """Temperature profile (deg C) for one shipment, one value per reading."""
    t = np.arange(n) * step_min
    base = rng.uniform(3.5, 6.0)
    trace = base + 0.4 * np.sin(2 * np.pi * t / rng.uniform(40, 90))
    if scenario == "gradual":
        start = rng.integers(n // 5, n // 2)
        rise = np.clip((np.arange(n) - start) * rng.uniform(0.04, 0.09), 0, None)
        trace = trace + rise
    elif scenario == "short_excursion":
        start = rng.integers(n // 5, 3 * n // 4)
        length = rng.integers(4, 12)          # 8-24 min
        trace[start:start + length] += rng.uniform(3.5, 6.0)
    elif scenario == "prolonged":
        start = rng.integers(n // 6, n // 3)
        length = rng.integers(30, 60)         # 60-120 min
        trace[start:start + length] += rng.uniform(4.0, 7.5)
    elif scenario == "sudden":
        start = rng.integers(n // 4, 3 * n // 4)
        trace[start:] += rng.uniform(5.0, 9.0)
    trace += rng.normal(0.0, 0.08, n)
    return np.clip(trace, -1.0, 20.0)


def label_readings(trace: np.ndarray, cfg: Config, step_min: float = 2.0):
    """Ground-truth thermal class per reading: 0 normal, 1 warning, 2 critical.

    Warning: outside the 2-8 deg C window but within the margin, for no longer
    than `critical_minutes`. Critical: beyond the margin, or out of the window
    for longer than `critical_minutes`.
    """
    th = cfg.thermal
    lo, hi, m = th.allowed_low_c, th.allowed_high_c, th.warning_margin_c
    labels = np.zeros(trace.size, dtype=int)
    out_minutes = 0.0
    for i, temp in enumerate(trace):
        outside = temp < lo or temp > hi
        out_minutes = out_minutes + step_min if outside else 0.0
        if not outside:
            labels[i] = 0
        elif temp > hi + m or temp < lo - m or out_minutes > th.critical_minutes:
            labels[i] = 2
        else:
            labels[i] = 1
    return labels


def generate_dataset(cfg: Config, seed: int = None):
    """Return a dict with wavelengths, spectra and per-reading metadata."""
    rng = np.random.default_rng(cfg.data.seed if seed is None else seed)
    wl = wavelength_axis(cfg)
    n = cfg.data.readings_per_shipment
    spectra, temps, labels, ship, minute, scen = [], [], [], [], [], []
    for sid in range(cfg.data.n_shipments):
        scenario = SCENARIOS[sid % len(SCENARIOS)]
        gain = rng.normal(1.0, cfg.sensor.gain_sd)
        trace = temperature_trace(scenario, n, rng)
        lab = label_readings(trace, cfg)
        for i, temp in enumerate(trace):
            spectra.append(spectrum(temp, wl, cfg, rng, gain))
        temps.append(trace)
        labels.append(lab)
        ship.append(np.full(n, sid))
        minute.append(np.arange(n) * 2.0)
        scen += [scenario] * n
    return {
        "wavelength": wl,
        "spectra": np.vstack(spectra),
        "temperature": np.concatenate(temps),
        "label": np.concatenate(labels),
        "shipment": np.concatenate(ship),
        "minute": np.concatenate(minute),
        "scenario": np.array(scen),
    }


def calibration_sweep(cfg: Config, temps=(2, 4, 6, 8, 10, 12, 15), repeats: int = 10, seed: int = 0):
    """Repeated spectra at fixed set-points, as in the calibration experiment."""
    rng = np.random.default_rng(seed)
    wl = wavelength_axis(cfg)
    rows = []
    for temp in temps:
        for r in range(repeats):
            rows.append((temp, r, spectrum(temp, wl, cfg, rng, rng.normal(1.0, cfg.sensor.gain_sd))))
    return wl, rows
