// Validation of the generators against their known theoretical properties.
// Each test simulates a large sample and checks that the sample statistic lies
// within 4 standard errors of the theoretical value. A correct generator fails
// this by chance with probability below 0.01%, so a failure signals a real bug,
// whichever compiler's random number library is used.
#include <gtest/gtest.h>

#include <cmath>

#include "sre/generators.hpp"
#include "sre/stats.hpp"

namespace {
constexpr double Z = 4.0;  // tolerance in standard errors
constexpr int BIG = 1'000'000;
}  // namespace

TEST(GBM, LogReturnMeanMatchesTheory) {
    const double mu = 0.08, sigma = 0.20, dt = 1.0 / 252;
    auto rng = sre::make_rng(42, 1);
    const auto m = sre::compute_moments(sre::log_returns(sre::gbm_path(100.0, mu, sigma, dt, BIG, rng)));

    const double true_mean = (mu - 0.5 * sigma * sigma) * dt;
    const double true_sd = sigma * std::sqrt(dt);
    EXPECT_NEAR(m.mean, true_mean, Z * true_sd / std::sqrt(BIG));
}

TEST(GBM, LogReturnVarianceMatchesTheory) {
    const double mu = 0.08, sigma = 0.20, dt = 1.0 / 252;
    auto rng = sre::make_rng(42, 2);
    const auto m = sre::compute_moments(sre::log_returns(sre::gbm_path(100.0, mu, sigma, dt, BIG, rng)));

    const double true_var = sigma * sigma * dt;
    // For normal data the sample variance has standard error var * sqrt(2 / n)
    EXPECT_NEAR(m.stdev * m.stdev, true_var, Z * true_var * std::sqrt(2.0 / BIG));
}

TEST(GBM, LogReturnsAreNormal) {
    auto rng = sre::make_rng(42, 3);
    const auto m = sre::compute_moments(sre::log_returns(sre::gbm_path(100.0, 0.08, 0.2, 1.0 / 252, BIG, rng)));
    // Standard errors of skewness and kurtosis for normal data: sqrt(6/n), sqrt(24/n)
    EXPECT_NEAR(m.skew, 0.0, Z * std::sqrt(6.0 / BIG));
    EXPECT_NEAR(m.kurt, 3.0, Z * std::sqrt(24.0 / BIG));
}

TEST(GBM, RejectsInvalidParameters) {
    auto rng = sre::make_rng(1, 1);
    EXPECT_THROW(sre::gbm_path(-1.0, 0.1, 0.2, 0.01, 10, rng), std::invalid_argument);
    EXPECT_THROW(sre::gbm_path(100.0, 0.1, 0.2, 0.0, 10, rng), std::invalid_argument);
}

TEST(NormalReturns, SharpeMatchesTarget) {
    auto rng = sre::make_rng(7, 1);
    const auto m = sre::compute_moments(sre::normal_returns(BIG, 0.001, 0.01, rng));
    // True SR = 0.1; the estimate's standard error is about sqrt((1 + SR^2/2) / n)
    EXPECT_NEAR(sre::sharpe_ratio(m), 0.1, Z * std::sqrt((1 + 0.005) / BIG));
}

TEST(StudentT, MomentsMatchTheory) {
    const double nu = 12.0, sd = 0.01, n = BIG;
    auto rng = sre::make_rng(7, 2);
    const auto m = sre::compute_moments(sre::student_t_returns(BIG, 0.0, sd, nu, rng));

    // standardised t moments, m8 needs nu > 8
    const double k = 3.0 + 6.0 / (nu - 4.0);
    const double m6 = 15.0 * (nu - 2) * (nu - 2) / ((nu - 4) * (nu - 6));
    const double m8 = 105.0 * std::pow(nu - 2, 3) / ((nu - 4) * (nu - 6) * (nu - 8));

    EXPECT_NEAR(m.mean, 0.0, Z * sd / std::sqrt(n));
    EXPECT_NEAR(m.stdev, sd, Z * sd * std::sqrt((k - 1) / (4 * n)));
    EXPECT_NEAR(m.skew, 0.0, Z * std::sqrt((m6 - 6 * k + 9) / n));
    EXPECT_NEAR(m.kurt, k, Z * std::sqrt((m8 - k * k - 4 * k * (m6 - k) + 4 * k * k * (k - 1)) / n));
}

TEST(StudentT, RejectsInfiniteKurtosis) {
    auto rng = sre::make_rng(1, 1);
    EXPECT_THROW(sre::student_t_returns(10, 0.0, 1.0, 4.0, rng), std::invalid_argument);
}

TEST(Reproducibility, SameSeedGivesIdenticalData) {
    auto a = sre::make_rng(123, 5, 9);
    auto b = sre::make_rng(123, 5, 9);
    EXPECT_EQ(sre::normal_returns(1000, 0, 1, a), sre::normal_returns(1000, 0, 1, b));
}

TEST(Reproducibility, DifferentReplicationsGiveDifferentData) {
    auto a = sre::make_rng(123, 5, 9);
    auto b = sre::make_rng(123, 6, 9);
    EXPECT_NE(sre::normal_returns(1000, 0, 1, a), sre::normal_returns(1000, 0, 1, b));
}
