"""Optical temperature calibration.

Fits Eq. (1) in log form, ln I = ln I0 - k (T - T0), together with the
linear peak shift, and inverts both to estimate temperature from a new
spectrum. If a sensing material responds non-linearly, `poly_degree` > 1
replaces the straight line with a polynomial in T.
"""

import numpy as np


class OpticalCalibration:
    def __init__(self, t0: float = 0.0, poly_degree: int = 1):
        self.t0 = t0
        self.poly_degree = poly_degree
        self.w_intensity = 0.5   # replaced in fit() by inverse-variance weighting

    def fit(self, temps, intensities, peaks):
        temps = np.asarray(temps, float)
        # Eq. (1) in log form
        slope, intercept = np.polyfit(temps - self.t0, np.log(intensities), 1)
        self.k = -slope
        self.i0 = float(np.exp(intercept))
        # inverse models (T as a function of the observable)
        self.inv_int = np.polyfit(np.log(intensities), temps, self.poly_degree)
        self.inv_peak = np.polyfit(peaks, temps, self.poly_degree)
        self.peak_fit = np.polyfit(temps, peaks, 1)
        # combine the two estimates with inverse-variance weights
        var_int = np.var(np.polyval(self.inv_int, np.log(intensities)) - temps)
        var_peak = np.var(np.polyval(self.inv_peak, peaks) - temps)
        self.w_intensity = float((1 / var_int) / (1 / var_int + 1 / var_peak))
        return self

    def intensity(self, temps):
        return self.i0 * np.exp(-self.k * (np.asarray(temps) - self.t0))

    def predict(self, intensities, peaks):
        t_int = np.polyval(self.inv_int, np.log(np.clip(intensities, 1e-6, None)))
        t_peak = np.polyval(self.inv_peak, peaks)
        return self.w_intensity * t_int + (1 - self.w_intensity) * t_peak

    def summary(self):
        return {
            "I0": self.i0,
            "k_per_C": self.k,
            "peak_nm_at_T0": float(np.polyval(self.peak_fit, self.t0)),
            "peak_shift_nm_per_C": float(self.peak_fit[0]),
            "weight_intensity_estimate": self.w_intensity,
        }


def estimation_error_percent(true_t, est_t, span: float):
    """Absolute estimation error as a percentage of the calibrated span."""
    return 100.0 * np.abs(np.asarray(est_t) - np.asarray(true_t)) / span
