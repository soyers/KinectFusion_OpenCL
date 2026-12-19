#pragma once

#include <CL/opencl.hpp>
#include <Eigen/Core>
#include <Eigen/Geometry>

#include "kinfu/intrinsics.hpp"

namespace kinfu::gpu {

// A matrix as kernel argument (Matrix4 in kernels/common.cl): a 4x4 matrix row by row, a 3x3 matrix
// M as the 4x4 matrix [[M, 0], [0, 1]]. The entries of a pose are rounded to float, the precision of
// the kernels.
[[nodiscard]] cl_float16 toFloat16(const Eigen::Isometry3d& pose);
[[nodiscard]] cl_float16 toFloat16(const Eigen::Matrix3f& matrix);

// The pinhole parameters (fx, fy, cx, cy) as kernel argument
[[nodiscard]] cl_float4 toFloat4(const Intrinsics& intrinsics);

} // namespace kinfu::gpu
