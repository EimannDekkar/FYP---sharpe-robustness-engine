"""Independent SciPy version of the metrics, used to cross-check the C++ tests.
Run it to print the reference values used in tests/test_metrics.cpp.
"""
import math

import numpy as np
from scipy.stats import norm

EULER_GAMMA = 0.5772156649015329


def moments(x):
    """Mean, sample std (ddof=1), skewness and raw kurtosis (population moments)."""
    x = np.asarray(x, dtype=float)
    d = x - x.mean()
    m2, m3, m4 = (d**2).mean(), (d**3).mean(), (d**4).mean()
    return x.mean(), x.std(ddof=1), m3 / m2**1.5, m4 / m2**2


def psr(sr, sr_star, n, skew, kurt):
    se = math.sqrt((1 - skew * sr + (kurt - 1) / 4 * sr**2) / (n - 1))
    return norm.cdf((sr - sr_star) / se)


def min_trl(sr, sr_star, skew, kurt, alpha=0.05):
    z = norm.ppf(1 - alpha)
    return 1 + (1 - skew * sr + (kurt - 1) / 4 * sr**2) * (z / (sr - sr_star)) ** 2


def expected_max_sr(k, var_sr):
    if k == 1:
        return 0.0
    return math.sqrt(var_sr) * ((1 - EULER_GAMMA) * norm.ppf(1 - 1 / k)
                                + EULER_GAMMA * norm.ppf(1 - 1 / (k * math.e)))


def dsr(sr, n, skew, kurt, k, var_sr):
    return psr(sr, expected_max_sr(k, var_sr), n, skew, kurt)


if __name__ == "__main__":
    print("moments([1,2,3,4,10])     =", moments([1, 2, 3, 4, 10]))
    print("psr(0.1, 0, 252, 0, 3)    =", repr(psr(0.1, 0.0, 252, 0.0, 3.0)))
    print("psr(0.1, 0, 252, -1, 6)   =", repr(psr(0.1, 0.0, 252, -1.0, 6.0)))
    print("psr(0.05, 0.02, 1000, -0.5, 5) =", repr(psr(0.05, 0.02, 1000, -0.5, 5.0)))
    print("min_trl(0.1, 0, 0, 3)     =", repr(min_trl(0.1, 0.0, 0.0, 3.0)))
    print("min_trl(0.1, 0, -1, 6)    =", repr(min_trl(0.1, 0.0, -1.0, 6.0)))
    print("expected_max_sr(100, 0.004) =", repr(expected_max_sr(100, 0.004)))
    print("expected_max_sr(1000, 0.004) =", repr(expected_max_sr(1000, 0.004)))
    print("dsr(0.15, 252, -0.5, 4, 100, 0.004) =", repr(dsr(0.15, 252, -0.5, 4.0, 100, 0.004)))
    print("norm.ppf(0.975)           =", repr(norm.ppf(0.975)))
    print("norm.ppf(1e-6)            =", repr(norm.ppf(1e-6)))
