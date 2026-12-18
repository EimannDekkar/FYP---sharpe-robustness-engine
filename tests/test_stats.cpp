// Tests for the moment calculations against values worked out independently
// in python/reference.py (NumPy).
#include <gtest/gtest.h>

#include "sre/stats.hpp"

TEST(Moments, MatchesPythonReference) {
    const auto m = sre::compute_moments({1, 2, 3, 4, 10});
    EXPECT_NEAR(m.mean, 4.0, 1e-12);
    EXPECT_NEAR(m.stdev, 3.5355339059327378, 1e-12);
    EXPECT_NEAR(m.skew, 1.1384199576606167, 1e-12);
    EXPECT_NEAR(m.kurt, 2.7880000000000003, 1e-12);
}

TEST(Moments, SymmetricDataHasZeroSkew) {
    const auto m = sre::compute_moments({-2, -1, 0, 1, 2});
    EXPECT_NEAR(m.skew, 0.0, 1e-12);
}

TEST(Moments, RejectsTooFewObservations) {
    EXPECT_THROW(sre::compute_moments({1, 2, 3}), std::invalid_argument);
}

TEST(Sharpe, IsMeanOverStdev) {
    const auto m = sre::compute_moments({1, 2, 3, 4, 10});
    EXPECT_NEAR(sre::sharpe_ratio(m), 4.0 / 3.5355339059327378, 1e-12);
}
