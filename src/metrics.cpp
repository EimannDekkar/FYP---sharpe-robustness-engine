#include "sre/metrics.hpp"

#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace sre {

double norm_cdf(double x) { return 0.5 * std::erfc(-x / std::numbers::sqrt2); }

double norm_ppf(double p) {
    if (!(p > 0.0 && p < 1.0)) throw std::invalid_argument("norm_ppf needs 0 < p < 1");
    // Acklam's approximation (~1e-9 rel. error)
    static const double a[] = {-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
                               1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00};
    static const double b[] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                               6.680131188771972e+01, -1.328068155288572e+01};
    static const double c[] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                               -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00};
    static const double d[] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
                               3.754408661907416e+00};
    const double plow = 0.02425;
    double x;
    if (p < plow) {
        const double q = std::sqrt(-2.0 * std::log(p));
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    } else if (p <= 1.0 - plow) {
        const double q = p - 0.5, r = q * q;
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
    } else {
        const double q = std::sqrt(-2.0 * std::log(1.0 - p));
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }
    // one Halley step to get to full double precision
    const double e = norm_cdf(x) - p;
    const double u = e * std::sqrt(2.0 * std::numbers::pi) * std::exp(0.5 * x * x);
    return x - u / (1.0 + 0.5 * x * u);
}

double sr_std_error(double sr, int n, double skew, double kurt) {
    if (n < 2) throw std::invalid_argument("need n >= 2");
    const double v = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr;
    // can go negative for extreme sample moments
    if (v <= 0.0) return std::numeric_limits<double>::quiet_NaN();
    return std::sqrt(v / (n - 1.0));
}

double normal_theory_prob(double sr, double sr_star, int n) { return psr(sr, sr_star, n, 0.0, 3.0); }

double psr(double sr, double sr_star, int n, double skew, double kurt) {
    return norm_cdf((sr - sr_star) / sr_std_error(sr, n, skew, kurt));
}

double min_trl(double sr, double sr_star, double skew, double kurt, double alpha) {
    if (sr <= sr_star) return std::numeric_limits<double>::infinity();
    const double z = norm_ppf(1.0 - alpha);
    const double v = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr;
    return 1.0 + v * std::pow(z / (sr - sr_star), 2);
}

double expected_max_sr(int k, double var_sr) {
    if (k < 1 || var_sr < 0.0) throw std::invalid_argument("invalid k or variance");
    if (k == 1) return 0.0;  // no selection
    const double gamma = 0.5772156649015329;  // Euler-Mascheroni
    return std::sqrt(var_sr) * ((1.0 - gamma) * norm_ppf(1.0 - 1.0 / k) +
                                gamma * norm_ppf(1.0 - 1.0 / (k * std::numbers::e)));
}

double dsr(double sr, int n, double skew, double kurt, int k, double var_sr) {
    return psr(sr, expected_max_sr(k, var_sr), n, skew, kurt);
}

double variance(const std::vector<double>& v) {
    if (v.size() < 2) return 0.0;
    double mean = 0.0;
    for (double x : v) mean += x;
    const double k = static_cast<double>(v.size());
    mean /= k;
    double ss = 0.0;
    for (double x : v) ss += (x - mean) * (x - mean);
    return ss / (k - 1.0);
}

}  // namespace sre
