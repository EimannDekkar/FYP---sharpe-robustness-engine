# Sharpe Robustness Engine

Final year project, BSc (Hons) Data Science, National College of Ireland, 2026/27.

A C++ engine for testing whether a trading strategy's backtested Sharpe ratio reflects
genuine skill or statistical luck. It simulates strategies whose true performance is
known, then measures how often each statistical test gets the answer wrong.

## What is implemented (mid-point, December 2026)

| Component | Status |
|---|---|
| Exact Geometric Brownian Motion price generator | Done, validated |
| Normal and Student-t return generators | Done, validated |
| One-pass moments (mean, sd, skewness, kurtosis) | Done, tested |
| Normal-theory test (Lo, 2002) | Done, tested |
| Probabilistic Sharpe Ratio and Minimum Track Record Length | Done, tested |
| Deflated Sharpe Ratio | Done, tested |
| Python reference implementation (cross-check) | Done |
| Pilot experiment: best of K luck-only strategies | Done |
| Independent NumPy version of the pilot (`python/pilot_numpy.py`) | Done |
| Skewed (mixture) generator, studentised bootstrap, Bonferroni correction, full experiment grid | Planned (see proposal) |

## Repository layout

```
include/sre/   header files (the public interface)
src/           C++ implementation
tests/         GoogleTest unit tests
apps/          experiment programs (pilot.cpp)
python/        reference implementation and plotting
results/       experiment output (CSV and figures)
```

## Build and test

Requires CMake 3.20+ and a C++20 compiler (Visual Studio 2022 or later, GCC 11+ or Clang 14+).
GoogleTest is downloaded automatically if it is not installed.

```
cmake -S . -B build
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

## Run the pilot experiment

```
build/Release/pilot results/pilot_results.csv 2000      (Windows / Visual Studio)
build/pilot results/pilot_results.csv 2000              (Linux / macOS)
python python/plot_pilot.py
```

Python needs: `pip install numpy scipy pandas matplotlib`.

## Reproducibility

Every replication draws from its own random stream derived from a fixed master seed and the
replication's index, never from the thread that runs it. The same build therefore produces
identical results with any number of threads.

Known limitation: the C++ standard fixes the Mersenne Twister's output but not how
`std::normal_distribution` turns it into normal draws, so Visual Studio and GCC give
statistically equivalent but not identical numbers. A portable normal sampler is planned
so that results match across compilers too.

## Conventions

- Sharpe ratios are per period (e.g. daily) unless labelled annualised.
- Kurtosis is raw kurtosis (3 for a normal distribution), as in Bailey and López de Prado (2012).
