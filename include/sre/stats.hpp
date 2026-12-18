#pragma once
#include <cstddef>
#include <vector>

namespace sre {

struct Moments {
    std::size_t n = 0;
    double mean = 0.0;
    double stdev = 0.0;  // n - 1 denominator
    double skew = 0.0;
    double kurt = 3.0;   // raw kurtosis, not excess (normal = 3)
};

// Single pass, Welford/Terriberry updates.
Moments compute_moments(const std::vector<double>& x);

// Per-period Sharpe ratio (not annualised).
double sharpe_ratio(const Moments& m);

}  // namespace sre
