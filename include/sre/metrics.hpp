// SRs are per period (daily etc.), kurtosis is raw (normal = 3).
#pragma once
#include <vector>

namespace sre {

double norm_cdf(double x);
double norm_ppf(double p);  // inverse CDF, 0 < p < 1

// SE of SR with skew/kurt adjustment (Mertens 2002). NaN if the variance term < 0.
double sr_std_error(double sr, int n, double skew, double kurt);

// M1, Lo (2002): same as psr() with skew 0, kurt 3
double normal_theory_prob(double sr, double sr_star, int n);

// M2, PSR (Bailey & Lopez de Prado 2012): P(true SR > sr_star)
double psr(double sr, double sr_star, int n, double skew, double kurt);

// MinTRL - inf when sr <= sr_star
double min_trl(double sr, double sr_star, double skew, double kurt, double alpha = 0.05);

// expected max SR of k independent zero-skill trials (Bailey & Lopez de Prado 2014)
double expected_max_sr(int k, double var_sr);

// DSR = psr() against expected_max_sr()
double dsr(double sr, int n, double skew, double kurt, int k, double var_sr);

// sample variance, k - 1 denominator
double variance(const std::vector<double>& v);

}  // namespace sre
