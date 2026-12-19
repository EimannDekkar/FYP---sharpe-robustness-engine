// Pilot: K strategies with true SR = 0, keep the best one, test it at 95%.
// Every pass is a false positive. Compares PSR (no selection correction) with DSR.
// usage: pilot [out.csv] [reps]
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "sre/generators.hpp"
#include "sre/metrics.hpp"
#include "sre/stats.hpp"

int main(int argc, char** argv) {
    const std::string out_path = argc > 1 ? argv[1] : "pilot_results.csv";
    const int reps = argc > 2 ? std::stoi(argv[2]) : 2000;

    const std::uint64_t seed = 20261209;
    const int n_obs = 252;                 // 1 year daily
    const double daily_sd = 0.01;
    const double threshold = 0.95;
    const std::vector<int> ks = {1, 2, 5, 10, 20, 50, 100, 200, 500, 1000};

    std::ofstream out(out_path);
    out << "k,replications,psr_false_positive_rate,dsr_false_positive_rate,mean_best_sr_annualised\n";

    const auto t0 = std::chrono::steady_clock::now();
    for (int k : ks) {
        long psr_fp = 0, dsr_fp = 0;
        std::vector<double> best_srs(reps);  // summed in order after the loop, so threads can't change it

        // each rep has its own stream from (seed, k, rep) -> thread count doesn't matter
#pragma omp parallel for reduction(+ : psr_fp, dsr_fp) schedule(dynamic, 16)
        for (int rep = 0; rep < reps; ++rep) {
            auto rng = sre::make_rng(seed, static_cast<std::uint64_t>(k), static_cast<std::uint64_t>(rep));

            std::vector<double> srs(k);
            sre::Moments best;
            double best_sr = -1e300;
            for (int i = 0; i < k; ++i) {
                const auto m = sre::compute_moments(sre::normal_returns(n_obs, 0.0, daily_sd, rng));
                srs[i] = sre::sharpe_ratio(m);
                if (srs[i] > best_sr) { best_sr = srs[i]; best = m; }
            }

            const int n = static_cast<int>(best.n);
            if (sre::psr(best_sr, 0.0, n, best.skew, best.kurt) > threshold) ++psr_fp;
            if (sre::dsr(best_sr, n, best.skew, best.kurt, k, sre::variance(srs)) > threshold) ++dsr_fp;
            best_srs[rep] = best_sr;
        }
        double sum_best_sr = 0.0;
        for (double s : best_srs) sum_best_sr += s;

        const double psr_rate = static_cast<double>(psr_fp) / reps;
        const double dsr_rate = static_cast<double>(dsr_fp) / reps;
        const double mean_best_ann = sum_best_sr / reps * std::sqrt(252.0);
        out << k << ',' << reps << ',' << psr_rate << ',' << dsr_rate << ',' << mean_best_ann << '\n';
        std::cout << "K=" << k << "  PSR false positives: " << psr_rate * 100 << "%"
                  << "  DSR false positives: " << dsr_rate * 100 << "%"
                  << "  best SR (annualised): " << mean_best_ann << '\n';
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "Done in " << secs << " s. Results written to " << out_path << '\n';
    return 0;
}
