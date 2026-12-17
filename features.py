"""Spectral and temporal feature extraction, including the integrated
spectral area of Eq. (4)."""

import numpy as np
import pandas as pd

from config import Config


FEATURE_COLUMNS = [
    "max_intensity",      # from S_c
    "peak_wavelength",    # centroid-refined peak position (nm)
    "fwhm",               # band width (nm)
    "area_norm",          # Eq. (4) on S_n between lambda_1 and lambda_2
    "area_corr",          # same window on S_c (absolute)
    "ratio_red_blue",     # intensity ratio of red and blue band wings
    "est_temp",           # temperature from the inverted calibration
    "d_est_temp",         # change since the previous reading of the shipment
    "minutes_out",        # running time with est_temp outside the window
    "max_dev_window",     # largest deviation from the window over the last 30 min
]


def integrated_area(wl: np.ndarray, spectra: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Eq. (4): A_s = integral of S(lambda) d lambda from lambda_1 to lambda_2."""
    m = (wl >= lo) & (wl <= hi)
    trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy >= 2.0 renamed trapz
    return trapz(np.atleast_2d(spectra)[:, m], wl[m], axis=1)


def peak_position(wl: np.ndarray, spectra: np.ndarray, half_window: int = 20) -> np.ndarray:
    """Intensity-weighted centroid around the maximum (sub-pixel peak)."""
    spectra = np.atleast_2d(spectra)
    idx = spectra.argmax(axis=1)
    out = np.empty(len(spectra))
    for r, i in enumerate(idx):
        a, b = max(i - half_window, 0), min(i + half_window + 1, wl.size)
        w = np.clip(spectra[r, a:b], 0, None)
        out[r] = (w * wl[a:b]).sum() / max(w.sum(), 1e-12)
    return out


def fwhm(wl: np.ndarray, spectra: np.ndarray) -> np.ndarray:
    spectra = np.atleast_2d(spectra)
    out = np.empty(len(spectra))
    for r, s in enumerate(spectra):
        half = s.max() / 2.0
        above = np.where(s >= half)[0]
        out[r] = wl[above[-1]] - wl[above[0]] if above.size > 1 else 0.0
    return out


def band_ratio(wl, spectra, blue=(495.0, 510.0), red=(535.0, 550.0)):
    spectra = np.atleast_2d(spectra)
    b = spectra[:, (wl >= blue[0]) & (wl <= blue[1])].mean(axis=1)
    r = spectra[:, (wl >= red[0]) & (wl <= red[1])].mean(axis=1)
    return r / np.where(np.abs(b) < 1e-9, 1e-9, b)


def spectral_features(wl, s_c, s_n, cfg: Config, calibration) -> pd.DataFrame:
    s = cfg.sensor
    max_i = s_c.max(axis=1)
    peak = peak_position(wl, s_c)
    df = pd.DataFrame({
        "max_intensity": max_i,
        "peak_wavelength": peak,
        "fwhm": fwhm(wl, s_c),
        "area_norm": integrated_area(wl, s_n, s.integ_lo_nm, s.integ_hi_nm),
        "area_corr": integrated_area(wl, s_c, s.integ_lo_nm, s.integ_hi_nm),
        "ratio_red_blue": band_ratio(wl, s_c),
    })
    df["est_temp"] = calibration.predict(max_i, peak)
    return df


def add_temporal_features(df: pd.DataFrame, shipment, minute, cfg: Config, window_min: float = 30.0):
    """Features that depend on the reading history of the same shipment."""
    th = cfg.thermal
    df = df.copy()
    df["shipment"] = shipment
    df["minute"] = minute
    df = df.sort_values(["shipment", "minute"])
    d_temp, out_min, max_dev = [], [], []
    for _, g in df.groupby("shipment", sort=False):
        est = g["est_temp"].to_numpy()
        mins = g["minute"].to_numpy()
        dev = np.maximum(est - th.allowed_high_c, th.allowed_low_c - est).clip(min=0)
        run = 0.0
        for i in range(len(g)):
            step = mins[i] - mins[i - 1] if i else 0.0
            run = run + step if dev[i] > 0 else 0.0
            out_min.append(run)
            d_temp.append(est[i] - est[i - 1] if i else 0.0)
            in_win = mins >= mins[i] - window_min
            in_win &= mins <= mins[i]
            max_dev.append(dev[in_win].max())
    df["d_est_temp"] = d_temp
    df["minutes_out"] = out_min
    df["max_dev_window"] = max_dev
    return df.sort_index()
