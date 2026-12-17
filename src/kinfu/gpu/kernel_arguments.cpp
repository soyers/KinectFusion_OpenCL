#include "gpu/kernel_arguments.hpp"

namespace kinfu::gpu {

cl_float16 toFloat16(const Eigen::Matrix4f& matrix)
{
    cl_float16 result;
    for (int row = 0; row < 4; ++row)
        for (int column = 0; column < 4; ++column)
            result.s[4 * row + column] = matrix(row, column);
    return result;
}

cl_float16 toFloat16(const Eigen::Matrix3f& matrix)
{
    Eigen::Matrix4f embedded = Eigen::Matrix4f::Identity();
    embedded.topLeftCorner<3, 3>() = matrix;
    return toFloat16(embedded);
}

} // namespace kinfu::gpu
