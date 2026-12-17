"""Spectral preprocessing: alignment, background subtraction (Eq. 2),
smoothing and standard normal variate normalisation (Eq. 3)."""

import numpy as np
from scipy.signal import savgol_filter


def align_to_grid(wl_src: np.ndarray, spectra: np.ndarray, wl_ref: np.ndarray) -> np.ndarray:
    """Resample spectra recorded on another wavelength axis onto `wl_ref`."""
    spectra = np.atleast_2d(spectra)
    return np.vstack([np.interp(wl_ref, wl_src, s) for s in spectra])


def estimate_background(wl: np.ndarray, spectra: np.ndarray, edge_nm: float = 12.0) -> np.ndarray:
    """B(lambda): straight line fitted to the band-free edges of each spectrum."""
    spectra = np.atleast_2d(spectra)
    mask = (wl <= wl[0] + edge_nm) | (wl >= wl[-1] - edge_nm)
    X = np.vstack([np.ones(mask.sum()), wl[mask]]).T
    coef, *_ = np.linalg.lstsq(X, spectra[:, mask].T, rcond=None)   # (2, n_spectra)
    return (np.vstack([np.ones_like(wl), wl]).T @ coef).T


def baseline_correct(wl: np.ndarray, spectra: np.ndarray) -> np.ndarray:
    """Eq. (2): S_c(lambda) = S_o(lambda) - B(lambda)."""
    return np.atleast_2d(spectra) - estimate_background(wl, spectra)


def smooth(spectra: np.ndarray, window: int = 15, order: int = 3) -> np.ndarray:
    """Savitzky-Golay smoothing along the wavelength axis."""
    return savgol_filter(np.atleast_2d(spectra), window, order, axis=1)


def snv(spectra: np.ndarray) -> np.ndarray:
    """Eq. (3): S_n = (S_c - mu_s) / sigma_s, computed per spectrum."""
    spectra = np.atleast_2d(spectra)
    mu = spectra.mean(axis=1, keepdims=True)
    sd = spectra.std(axis=1, keepdims=True)
    return (spectra - mu) / np.where(sd == 0, 1.0, sd)


def preprocess(wl: np.ndarray, spectra: np.ndarray):
    """Full chain. Returns (S_c, S_n).

    S_c keeps absolute intensity, which carries the Eq. (1) temperature
    information; S_n removes probe gain and is used for band-shape features.
    """
    s_c = smooth(baseline_correct(wl, spectra))
    return s_c, snv(s_c)
