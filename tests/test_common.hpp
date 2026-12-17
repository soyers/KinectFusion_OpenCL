#ifndef KINFU_TESTS_COMMON_HPP
#define KINFU_TESTS_COMMON_HPP

#include <algorithm>
#include <cmath>
#include <vector>

#include <gtest/gtest.h>

#include "OpenclFrame.hpp"

namespace testing_helpers
{

// Building all kernels takes a moment, so every test binary shares one OpenCL context. The tests
// build the kernels with warnings as errors.
inline OpenclFrame& sharedFrame()
{
    static OpenclFrame frame("-Werror");
    return frame;
}

inline float percentile(const std::vector<float>& values, float p)
{
    if (values.empty()) return std::nanf("");
    std::vector<float> sorted(values);
    std::sort(sorted.begin(), sorted.end());
    size_t idx = static_cast<size_t>(p * (sorted.size() - 1) + 0.5f);
    return sorted[std::min(idx, sorted.size() - 1)];
}

}

#endif
