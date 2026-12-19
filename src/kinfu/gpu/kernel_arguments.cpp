#include "gpu/kernel_arguments.hpp"

namespace kinfu::gpu {
namespace {

template <typename Matrix>
cl_float16 rowByRow(const Matrix& matrix)
{
    cl_float16 result;
    for (int row = 0; row < 4; ++row)
        for (int column = 0; column < 4; ++column)
            result.s[4 * row + column] = static_cast<float>(matrix(row, column));
    return result;
}

} // namespace

cl_float16 toFloat16(const Eigen::Isometry3d& pose)
{
    return rowByRow(pose.matrix());
}

cl_float16 toFloat16(const Eigen::Matrix3f& matrix)
{
    Eigen::Matrix4f embedded = Eigen::Matrix4f::Identity();
    embedded.topLeftCorner<3, 3>() = matrix;
    return rowByRow(embedded);
}

cl_float4 toFloat4(const Intrinsics& intrinsics)
{
    return {{intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy}};
}

} // namespace kinfu::gpu
