#pragma once

namespace kinfu {

// The measured depths that the reconstruction uses, those in (min, max] [m]. The kernels apply the
// same rule (isValidDepth in kernels/common.cl).
struct DepthRange {
    float min = 0.01f;
    float max = 3.f;

    // False for NaN
    [[nodiscard]] constexpr bool contains(float depth) const { return depth > min && depth <= max; }
};

} // namespace kinfu
