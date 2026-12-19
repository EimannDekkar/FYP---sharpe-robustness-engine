"""NumPy version of the pilot (apps/pilot.cpp), to cross-check the C++ rates.
Different random numbers, so the rates should agree within noise, not exactly.
usage: python python/pilot_numpy.py [cpp_results.csv] [reps]
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

from reference import expected_max_sr

N_OBS, SD, THRESHOLD, SEED = 252, 0.01, 0.95, 20261209
KS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]


def psr(sr, sr_star, n, skew, kurt):
    v = 1 - skew * sr + (kurt - 1) / 4 * sr**2
    return norm.cdf((sr - sr_star) / np.sqrt(v / (n - 1)))


def z_two_props(x1, n1, x2, n2):
    p = (x1 + x2) / (n1 + n2)
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return 0.0 if se == 0 else (x1 / n1 - x2 / n2) / se


def run(k, reps, rng, chunk=200):
    psr_fp = dsr_fp = 0
    best_sum = emax_sum = 0.0
    for start in range(0, reps, chunk):
        r = min(chunk, reps - start)
        x = rng.normal(0.0, SD, size=(r, k, N_OBS))
        d = x - x.mean(axis=2, keepdims=True)
        m2, m3, m4 = (d**2).mean(axis=2), (d**3).mean(axis=2), (d**4).mean(axis=2)
        sr = x.mean(axis=2) / x.std(axis=2, ddof=1)

        i = sr.argmax(axis=1)
        rows = np.arange(r)
        best = sr[rows, i]
        skew, kurt = (m3 / m2**1.5)[rows, i], (m4 / m2**2)[rows, i]
        var_sr = sr.var(axis=1, ddof=1) if k > 1 else np.zeros(r)
        emax = np.array([expected_max_sr(k, v) for v in var_sr])

        psr_fp += int((psr(best, 0.0, N_OBS, skew, kurt) > THRESHOLD).sum())
        dsr_fp += int((psr(best, emax, N_OBS, skew, kurt) > THRESHOLD).sum())
        best_sum += best.sum()
        emax_sum += emax.sum()
    return psr_fp, dsr_fp, best_sum / reps, emax_sum / reps


def main():
    cpp = pd.read_csv(sys.argv[1]).set_index("k") if len(sys.argv) > 1 else None
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    rng = np.random.default_rng(SEED)

    # last column: |z| above ~3 would be a real difference, not noise
    print("   K   PSR %   DSR %  best SR (ann.)  vs E[max]   z vs C++ (PSR, DSR)")
    for k in KS:
        psr_fp, dsr_fp, best, emax = run(k, reps, rng)
        gap = f"{(best / emax - 1) * 100:+6.1f}%" if k > 1 else "-"
        line = f"{k:4d} {psr_fp / reps * 100:7.2f} {dsr_fp / reps * 100:7.2f} {best * np.sqrt(252):15.2f} {gap:>10}"
        if cpp is not None:
            n = int(cpp.loc[k, "replications"])
            z_psr = z_two_props(psr_fp, reps, round(cpp.loc[k, "psr_false_positive_rate"] * n), n)
            z_dsr = z_two_props(dsr_fp, reps, round(cpp.loc[k, "dsr_false_positive_rate"] * n), n)
            line += f"   {z_psr:+.2f}, {z_dsr:+.2f}"
        print(line)


if __name__ == "__main__":
    main()
