#pragma once

#include <cstdint>
#include <span>

namespace kinfu {

// Whether two depths [m] can be of the same surface, for the noise of the sensor and the errors of the pose and of the
// model. False if one of them is NaN.
[[nodiscard]] bool depthsAgree(float measured, float predicted);

// How the depth measured in a frame compares with the depth that the model predicts for its pose, in
// numbers of pixels. An agreeing pixel has a predicted depth within the tolerance of the measured one, or
// a neighbour that has: along silhouettes, a small error of the pose moves a pixel to the other surface.
struct DepthConsistency {
    std::int64_t measured = 0;  // with a measured depth
    std::int64_t predicted = 0; // of those, with a predicted depth
    std::int64_t agreeing = 0;  // of those
    // Of those, not agreeing and behind the predicted surface, which the camera must have seen through. The
    // others are in front of it, which something that has been added to the scene explains as well.
    std::int64_t behind = 0;
};

// Compares images of width x height depths in metres, row by row, NaN where there is none. Throws
// std::invalid_argument if one has another size.
[[nodiscard]] DepthConsistency compareDepths(std::span<const float> measured, std::span<const float> predicted,
                                             int width, int height);

} // namespace kinfu
