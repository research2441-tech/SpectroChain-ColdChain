"""Short-horizon prediction of ordering-service congestion.

A ridge regression on lagged 1-s window statistics (arrivals, queue length,
mean confirmation latency) predicts the queue length of the next window. The
prediction, scaled by one second of service capacity, gives the normalised
congestion N in [0, 1] used by the adaptive controller and by Eq. (8).
"""

import numpy as np
from sklearn.linear_model import Ridge


class CongestionPredictor:
    def __init__(self, lags: int = 3, capacity_tps: float = 600.0, alpha: float = 1.0):
        self.lags = lags
        self.capacity = capacity_tps
        self.model = Ridge(alpha=alpha)
        self.fitted = False

    def _design(self, arrivals, queue, latency):
        X, y = [], []
        for t in range(self.lags, len(queue) - 1):
            X.append(np.r_[arrivals[t - self.lags + 1:t + 1], queue[t - self.lags + 1:t + 1],
                           latency[t - self.lags + 1:t + 1]])
            y.append(queue[t + 1])
        return np.array(X), np.array(y)

    def fit(self, arrivals, queue, latency):
        X, y = self._design(np.asarray(arrivals, float), np.asarray(queue, float), np.asarray(latency, float))
        self.model.fit(X, y)
        self.fitted = True
        pred = self.model.predict(X)
        self.train_mae = float(np.mean(np.abs(pred - y)))
        return self

    def congestion(self, arrivals_hist, queue_hist, latency_hist) -> float:
        """Normalised congestion N for the coming window."""
        if not self.fitted or len(queue_hist) < self.lags:
            return 0.0
        x = np.r_[arrivals_hist[-self.lags:], queue_hist[-self.lags:], latency_hist[-self.lags:]]
        q_next = max(float(self.model.predict(x[None, :])[0]), 0.0)
        return float(np.clip(q_next / self.capacity, 0.0, 1.0))
