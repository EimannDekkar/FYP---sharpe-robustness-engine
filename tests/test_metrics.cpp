// Tests for the Sharpe ratio metrics. Reference values come from the
// independent SciPy implementation in python/reference.py.
#include <gtest/gtest.h>

#include <cmath>

#include "sre/metrics.hpp"

namespace {
constexpr double TOL = 1e-9;
}

TEST(Normal, InverseCdfMatchesSciPy) {
    EXPECT_NEAR(sre::norm_ppf(0.975), 1.959963984540054, TOL);
    EXPECT_NEAR(sre::norm_ppf(1e-6), -4.753424308822899, TOL);
}

TEST(Normal, InverseCdfRoundTrips) {
    for (double p : {1e-10, 0.01, 0.3, 0.5, 0.7, 0.99, 1 - 1e-10})
        EXPECT_NEAR(sre::norm_cdf(sre::norm_ppf(p)), p, 1e-12 + 1e-9 * p);
}

TEST(PSR, MatchesPythonReference) {
    EXPECT_NEAR(sre::psr(0.1, 0.0, 252, 0.0, 3.0), 0.9429868610243624, TOL);
    EXPECT_NEAR(sre::psr(0.1, 0.0, 252, -1.0, 6.0), 0.933459000948915, TOL);
    EXPECT_NEAR(sre::psr(0.05, 0.02, 1000, -0.5, 5.0), 0.825217621673253, TOL);
}

TEST(PSR, NegativeSkewAndFatTailsReduceConfidence) {
    // The core idea of PSR: the same Sharpe ratio is less convincing when
    // returns are negatively skewed and fat-tailed.
    EXPECT_LT(sre::psr(0.1, 0.0, 252, -1.0, 6.0), sre::psr(0.1, 0.0, 252, 0.0, 3.0));
}

TEST(PSR, EqualsHalfWhenSharpeEqualsBenchmark) {
    EXPECT_NEAR(sre::psr(0.08, 0.08, 500, -0.3, 4.0), 0.5, TOL);
}

TEST(PSR, ReducesToNormalTheoryForNormalReturns) {
    EXPECT_NEAR(sre::psr(0.12, 0.0, 300, 0.0, 3.0), sre::normal_theory_prob(0.12, 0.0, 300), TOL);
}

TEST(PSR, InvalidMomentsGiveNaN) {
    // 1 - skew*SR + (kurt-1)/4*SR^2 < 0: the formula breaks down
    EXPECT_TRUE(std::isnan(sre::sr_std_error(2.0, 100, 5.0, 3.0)));
}

TEST(MinTRL, MatchesPythonReference) {
    EXPECT_NEAR(sre::min_trl(0.1, 0.0, 0.0, 3.0), 272.907117136589, 1e-7);
    EXPECT_NEAR(sre::min_trl(0.1, 0.0, -1.0, 6.0), 301.99170926811473, 1e-7);
}

TEST(MinTRL, IsConsistentWithPSR) {
    // With exactly MinTRL observations, PSR should reach the 95% threshold.
    const double n = sre::min_trl(0.1, 0.0, -1.0, 6.0);
    EXPECT_GE(sre::psr(0.1, 0.0, static_cast<int>(std::ceil(n)), -1.0, 6.0), 0.95);
    EXPECT_LT(sre::psr(0.1, 0.0, static_cast<int>(std::ceil(n)) - 1, -1.0, 6.0), 0.95);
}

TEST(MinTRL, InfiniteWhenSharpeNotAboveBenchmark) {
    EXPECT_TRUE(std::isinf(sre::min_trl(0.05, 0.05, 0.0, 3.0)));
}

TEST(DSR, ExpectedMaxMatchesPythonReference) {
    EXPECT_NEAR(sre::expected_max_sr(100, 0.004), 0.1600493799185831, TOL);
    EXPECT_NEAR(sre::expected_max_sr(1000, 0.004), 0.2058719608751497, TOL);
}

TEST(DSR, ExpectedMaxGrowsWithNumberOfTrials) {
    EXPECT_LT(sre::expected_max_sr(10, 0.004), sre::expected_max_sr(100, 0.004));
    EXPECT_LT(sre::expected_max_sr(100, 0.004), sre::expected_max_sr(1000, 0.004));
}

TEST(DSR, MatchesPythonReference) {
    EXPECT_NEAR(sre::dsr(0.15, 252, -0.5, 4.0, 100, 0.004), 0.43944891487678844, TOL);
}

TEST(DSR, SingleTrialEqualsPSRAgainstZero) {
    EXPECT_NEAR(sre::dsr(0.1, 252, -0.5, 4.0, 1, 0.004), sre::psr(0.1, 0.0, 252, -0.5, 4.0), TOL);
}
