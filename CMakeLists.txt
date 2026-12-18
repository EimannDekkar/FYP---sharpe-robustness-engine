cmake_minimum_required(VERSION 3.20)
project(SharpeRobustnessEngine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Default to an optimised build: the experiments run millions of simulations
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenMP)

# ---- Core library: generators, statistics and metrics ----
add_library(sre src/stats.cpp src/generators.cpp src/metrics.cpp)
target_include_directories(sre PUBLIC include)
if(OpenMP_CXX_FOUND)
  target_link_libraries(sre PUBLIC OpenMP::OpenMP_CXX)
endif()

# ---- Pilot experiment: best-of-K luck-only strategies ----
add_executable(pilot apps/pilot.cpp)
target_link_libraries(pilot PRIVATE sre)

# ---- Unit tests (GoogleTest: use an installed copy, otherwise download it) ----
find_package(GTest QUIET)
if(NOT GTest_FOUND)
  include(FetchContent)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.zip
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)  # needed on Windows/MSVC
  FetchContent_MakeAvailable(googletest)
endif()

enable_testing()
add_executable(unit_tests tests/test_stats.cpp tests/test_generators.cpp tests/test_metrics.cpp)
target_link_libraries(unit_tests PRIVATE sre GTest::gtest_main)
include(GoogleTest)
gtest_discover_tests(unit_tests)
