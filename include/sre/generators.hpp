#pragma once
#include <cstdint>
#include <random>
#include <vector>

namespace sre {

using Rng = std::mt19937_64;

// One generator per replication, seeded from (master_seed, a, b) so results
// don't depend on which thread runs it.
Rng make_rng(std::uint64_t master_seed, std::uint64_t a, std::uint64_t b = 0);

// GBM with the exact log-normal step (no Euler error, prices stay positive):
//   S(t+dt) = S(t) * exp((mu - sigma^2/2) dt + sigma sqrt(dt) Z)
// returns steps + 1 prices
std::vector<double> gbm_path(double s0, double mu, double sigma, double dt,
                             int steps, Rng& rng);

std::vector<double> log_returns(const std::vector<double>& prices);

// true SR = mean / sd
std::vector<double> normal_returns(int n, double mean, double sd, Rng& rng);

// Student-t rescaled to standard deviation sd. kurt = 3 + 6/(nu - 4), so nu > 4.
std::vector<double> student_t_returns(int n, double mean, double sd, double nu, Rng& rng);

}  // namespace sre
