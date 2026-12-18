#include "reference.hpp"

#include <cmath>
#include <cstddef>
#include <numbers>

#include "kernels/icp_layout.h"

namespace kinfu::test::reference {
namespace {

std::size_t index(int x, int y, int width)
{
    return static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x);
}

} // namespace

void accumulate(IcpSums& sums, const Eigen::Vector3d& v, const Eigen::Vector3d& vm, const Eigen::Vector3d& nm)
{
    const double r = nm.dot(vm - v);
    Vector6d J;
    J << v.cross(nm), nm;
    std::size_t k = ICP_A;
    for (Eigen::Index a = 0; a < 6; ++a) {
        for (Eigen::Index b = a; b < 6; ++b)
            sums[k++] += J(a) * J(b);
        sums[ICP_B + static_cast<std::size_t>(a)] += J(a) * r;
    }
    sums[ICP_RESIDUAL_SQUARED] += r * r;
    sums[ICP_INLIERS] += 1.;
    sums[ICP_DEPTH] += v.z();
}

IcpSums icpSums(const HostMaps& current, const HostMaps& model, const Intrinsics& level,
                const Eigen::Isometry3d& T_prev_camera, float maxDistance, float maxAngleDeg)
{
    // The kernel receives the pose in float: decide with exactly those values.
    const Eigen::Matrix4f pose = T_prev_camera.matrix().cast<float>();
    const Eigen::Matrix3f rotation = pose.topLeftCorner<3, 3>();
    const Eigen::Vector3f translation = pose.topRightCorner<3, 1>();
    const float minCosAngle = std::cos(maxAngleDeg * std::numbers::pi_v<float> / 180.f);
    IcpSums sums{};
    for (std::size_t i = 0; i < current.pixels(); ++i) {
        const Eigen::Vector3f vc = current.vertex(i);
        const Eigen::Vector3f nc = current.normal(i);
        if (!(vc.z() > 0.f) || std::isnan(nc.x()))
            continue;
        sums[ICP_VALID] += 1.;
        const Eigen::Vector3f v = rotation * vc + translation;
        if (!(v.z() > 0.f))
            continue;
        const float u = level.fx * v.x() / v.z() + level.cx;
        const float w = level.fy * v.y() / v.z() + level.cy;
        if (!(u >= -0.5f && u < static_cast<float>(level.width) - 0.5f && w >= -0.5f &&
              w < static_cast<float>(level.height) - 0.5f))
            continue;
        // convert_int_rte: to nearest, ties to even, as std::nearbyint in the default rounding mode
        const std::size_t j =
            index(static_cast<int>(std::nearbyint(u)), static_cast<int>(std::nearbyint(w)), level.width);
        const Eigen::Vector3f vm = model.vertex(j);
        const Eigen::Vector3f nm = model.normal(j);
        if (!((vm - v).squaredNorm() <= maxDistance * maxDistance))
            continue;
        if (!((rotation * nc).dot(nm) >= minCosAngle))
            continue;
        accumulate(sums, rotation.cast<double>() * vc.cast<double>() + translation.cast<double>(), vm.cast<double>(),
                   nm.cast<double>());
    }
    return sums;
}

} // namespace kinfu::test::reference
