"""Thermal-event urgency (Eqs. 6-7) and transaction priority (Eqs. 8-9)."""

import numpy as np

from config import Config


def check_weights(cfg: Config):
    """Eq. (7): w1 + w2 + w3 = 1 and Eq. (9): alpha + beta + gamma = 1."""
    p = cfg.priority
    if not np.isclose(sum(p.w), 1.0):
        raise ValueError(f"urgency weights must sum to 1 (Eq. 7), got {sum(p.w):.4f}")
    if not np.isclose(p.alpha + p.beta + p.gamma, 1.0):
        raise ValueError("priority weights must sum to 1 (Eq. 9)")
    if min(*p.w, p.alpha, p.beta, p.gamma) < 0:
        raise ValueError("weights must be non-negative")


def risk_severity(proba: np.ndarray) -> np.ndarray:
    """R_i: expected severity from class probabilities (normal 0, warning 0.5, critical 1)."""
    proba = np.atleast_2d(proba)
    return proba @ np.array([0.0, 0.5, 1.0])


def urgency(proba, minutes_out, max_dev, cfg: Config) -> np.ndarray:
    """Eq. (6): U_i = w1 R_i + w2 D_i + w3 M_i, each term in [0, 1]."""
    th, (w1, w2, w3) = cfg.thermal, cfg.priority.w
    r = risk_severity(proba)
    d = np.clip(np.asarray(minutes_out) / th.max_duration_min, 0, 1)
    m = np.clip(np.asarray(max_dev) / th.max_magnitude_c, 0, 1)
    return w1 * r + w2 * d + w3 * m


def priority(u, n, q, cfg: Config):
    """Eq. (8): P_i = alpha U_i + beta N_i + gamma Q_i.

    U_i : urgency of the event carried by transaction i (0 for routine updates)
    N_i : predicted network congestion when transaction i was submitted, in [0, 1]
    Q_i : queue condition seen by transaction i, taken here as its waiting time
          normalised by the client timeout, in [0, 1]. Because Q_i grows while
          a transaction waits, routine updates cannot starve behind alerts.
    """
    p = cfg.priority
    return p.alpha * np.asarray(u) + p.beta * np.asarray(n) + p.gamma * np.asarray(q)
