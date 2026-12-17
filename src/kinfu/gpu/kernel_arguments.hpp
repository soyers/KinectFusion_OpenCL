#pragma once

#include <CL/opencl.hpp>
#include <Eigen/Core>

namespace kinfu::gpu {

// A matrix as kernel argument (Matrix4 in kernels/common.cl): a 4x4 matrix row by row, a 3x3 matrix
// M as the 4x4 matrix [[M, 0], [0, 1]].
[[nodiscard]] cl_float16 toFloat16(const Eigen::Matrix4f& matrix);
[[nodiscard]] cl_float16 toFloat16(const Eigen::Matrix3f& matrix);

} // namespace kinfu::gpu
