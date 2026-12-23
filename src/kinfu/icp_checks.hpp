#pragma once

#include <cstdint>

#include <Eigen/Geometry>

#include "kinfu/icp_settings.hpp"
#include "kinfu/tracking_status.hpp"

namespace kinfu {

// The rules of the ICP that judge a frame by counts of pixels and by its motion, apart from the
// solution of the normal equations

// The inliers that a pyramid level with the given number of pixels needs, max(minInliers,
// minInlierFraction * pixels)
[[nodiscard]] double requiredInliers(const IcpSolverSettings& settings, std::int64_t pixels);

// Ok, or Implausible if the per-frame motion T_prev_camera is too large or the inliers of the last
// iteration on level 0 are too small a share of its valid points.
[[nodiscard]] TrackingStatus checkPlausibility(const IcpSolverSettings& settings,
                                               const Eigen::Isometry3d& T_prev_camera, double inliers,
                                               double validPoints);

} // namespace kinfu
