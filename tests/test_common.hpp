#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include <gtest/gtest.h>

#include "kinfu/opencl_frame.hpp"

namespace kinfu::test {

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

} // namespace kinfu::test
