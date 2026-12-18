#include "sre/stats.hpp"

#include <cmath>
#include <stdexcept>

namespace sre {

Moments compute_moments(const std::vector<double>& x) {
    if (x.size() < 4) throw std::invalid_argument("need at least 4 observations");

    // running central moments - avoids the cancellation you get with sum(x^2)
    double n = 0.0, mean = 0.0, M2 = 0.0, M3 = 0.0, M4 = 0.0;
    for (double v : x) {
        const double n1 = n;
        n += 1.0;
        const double delta = v - mean;
        const double delta_n = delta / n;
        const double delta_n2 = delta_n * delta_n;
        const double term1 = delta * delta_n * n1;
        mean += delta_n;
        M4 += term1 * delta_n2 * (n * n - 3.0 * n + 3.0) + 6.0 * delta_n2 * M2 - 4.0 * delta_n * M3;
        M3 += term1 * delta_n * (n - 2.0) - 3.0 * delta_n * M2;
        M2 += term1;
    }

    Moments m;
    m.n = x.size();
    m.mean = mean;
    m.stdev = std::sqrt(M2 / (n - 1.0));
    // skew/kurt use divide-by-n moments, same as Bailey & Lopez de Prado (2012)
    m.skew = std::sqrt(n) * M3 / std::pow(M2, 1.5);
    m.kurt = n * M4 / (M2 * M2);
    return m;
}

double sharpe_ratio(const Moments& m) {
    if (m.stdev <= 0.0) throw std::invalid_argument("standard deviation must be positive");
    return m.mean / m.stdev;
}

}  // namespace sre
