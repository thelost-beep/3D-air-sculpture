"""
one_euro_filter.py – One Euro Filter for low-latency, low-jitter signal smoothing.
Far superior to EMA for hand tracking because it adapts speed:
  - Slow movement → very smooth (high filtering)
  - Fast movement → low latency (less filtering)
"""
import math


class OneEuroFilter:
    """1D One Euro Filter."""

    def __init__(self, freq: float = 30.0, min_cutoff: float = 1.0,
                 beta: float = 0.05, d_cutoff: float = 1.0):
        self._freq      = freq
        self._min_cutoff = min_cutoff
        self._beta      = beta
        self._d_cutoff  = d_cutoff
        self._x_prev    = None
        self._dx_prev   = 0.0

    def __call__(self, x: float, freq: float = None) -> float:
        if freq is not None:
            self._freq = freq
        if self._x_prev is None:
            self._x_prev = x
            return x

        # Derivative (smoothed)
        dx_raw    = (x - self._x_prev) * self._freq
        a_dx      = self._alpha(self._d_cutoff)
        dx        = a_dx * dx_raw + (1.0 - a_dx) * self._dx_prev

        # Adaptive cutoff
        cutoff    = self._min_cutoff + self._beta * abs(dx)
        a         = self._alpha(cutoff)
        x_hat     = a * x + (1.0 - a) * self._x_prev

        self._x_prev  = x_hat
        self._dx_prev = dx
        return x_hat

    def _alpha(self, cutoff: float) -> float:
        te  = 1.0 / self._freq
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / te)


class OneEuroFilterVec:
    """N-dimensional One Euro Filter (one filter per axis)."""

    def __init__(self, ndim: int, freq: float = 30.0,
                 min_cutoff: float = 1.2, beta: float = 0.08, d_cutoff: float = 1.0):
        self._filters = [OneEuroFilter(freq, min_cutoff, beta, d_cutoff)
                         for _ in range(ndim)]

    def __call__(self, vec, freq: float = None):
        return [f(v, freq) for f, v in zip(self._filters, vec)]
