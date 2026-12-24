#pragma once

#include <cstddef>

#include <Eigen/Core>

#include "kinfu/icp_settings.hpp"
#include "kinfu/intrinsics.hpp"

namespace kinfu {

// The largest number of pixels of an image: the kernels index the planar maps of 3 values per pixel
// with 32-bit unsigned integers
inline constexpr std::size_t kMaxPixels = 0xffffffffu / 3;

// intrinsics, after checking that they describe an image (positive size, at most kMaxPixels pixels,
// positive and finite focal lengths, finite principal point). Throws std::invalid_argument otherwise.
const Intrinsics& validated(const Intrinsics& intrinsics);

// intrinsics, after checking them like validated and that the image has at least one pixel on every
// level of the pyramid of the tracking (Intrinsics::level up to kPyramidLevels - 1). Throws
// std::invalid_argument otherwise.
const Intrinsics& validatedForPyramid(const Intrinsics& intrinsics);

// images, after checking intrinsics like validated, that images is positive, and that this number of images has at
// most kMaxPixels pixels together: the maps of several images follow one another in a buffer. Throws
// std::invalid_argument otherwise.
int validatedImages(const Intrinsics& intrinsics, int images);

// The camera matrix K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
[[nodiscard]] Eigen::Matrix3f cameraMatrix(const Intrinsics& intrinsics);

[[nodiscard]] std::size_t pixelCount(const Intrinsics& intrinsics);

} // namespace kinfu
