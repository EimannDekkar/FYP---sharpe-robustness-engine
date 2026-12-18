#include "sre/generators.hpp"

#include <cmath>
#include <stdexcept>

namespace sre {

Rng make_rng(std::uint64_t master_seed, std::uint64_t a, std::uint64_t b) {
    // seed_seq so that replications 1, 2, 3... don't get correlated streams
    std::seed_seq seq{
        static_cast<std::uint32_t>(master_seed), static_cast<std::uint32_t>(master_seed >> 32),
        static_cast<std::uint32_t>(a), static_cast<std::uint32_t>(a >> 32),
        static_cast<std::uint32_t>(b), static_cast<std::uint32_t>(b >> 32)};
    return Rng(seq);
}

std::vector<double> gbm_path(double s0, double mu, double sigma, double dt, int steps, Rng& rng) {
    if (s0 <= 0.0 || sigma < 0.0 || dt <= 0.0 || steps < 1)
        throw std::invalid_argument("invalid GBM parameters");
    std::normal_distribution<double> z(0.0, 1.0);
    const double drift = (mu - 0.5 * sigma * sigma) * dt;
    const double vol = sigma * std::sqrt(dt);

    std::vector<double> s(steps + 1);
    s[0] = s0;
    for (int t = 0; t < steps; ++t) s[t + 1] = s[t] * std::exp(drift + vol * z(rng));
    return s;
}

std::vector<double> log_returns(const std::vector<double>& prices) {
    std::vector<double> r;
    r.reserve(prices.size() - 1);
    for (std::size_t t = 1; t < prices.size(); ++t) r.push_back(std::log(prices[t] / prices[t - 1]));
    return r;
}

std::vector<double> normal_returns(int n, double mean, double sd, Rng& rng) {
    std::normal_distribution<double> dist(mean, sd);
    std::vector<double> r(n);
    for (auto& v : r) v = dist(rng);
    return r;
}

std::vector<double> student_t_returns(int n, double mean, double sd, double nu, Rng& rng) {
    if (nu <= 4.0) throw std::invalid_argument("nu must be > 4 so that kurtosis is finite");
    // var of t(nu) is nu / (nu - 2)
    std::student_t_distribution<double> t(nu);
    const double scale = sd * std::sqrt((nu - 2.0) / nu);
    std::vector<double> r(n);
    for (auto& v : r) v = mean + scale * t(rng);
    return r;
}

}  // namespace sre
