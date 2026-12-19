#include "reference.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>

#include "kernels/icp_layout.h"
#include "kinfu/preprocessing.hpp"

namespace kinfu::test::reference {
namespace {

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

std::size_t index(int x, int y, int width)
{
    return static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x);
}

// Binomial weight 1 4 6 4 1 of an offset in [-2, 2].
double binomial(int offset)
{
    constexpr std::array<double, 5> kWeights{1., 4., 6., 4., 1.};
    return kWeights[static_cast<std::size_t>(offset + 2)];
}

Eigen::Vector3d backproject(int u, int v, double z, const Intrinsics& level)
{
    return {(u - static_cast<double>(level.cx)) / level.fx * z, (v - static_cast<double>(level.cy)) / level.fy * z, z};
}

} // namespace

std::vector<float> bilateralFilter(std::span<const float> depth, int width, int height)
{
    const double spatialFactor = 1. / (2. * kBilateralSigmaSpatial * kBilateralSigmaSpatial);
    const double rangeFactor = 1. / (2. * kBilateralSigmaRange * kBilateralSigmaRange);
    std::vector<float> filtered(depth.size(), kNaN);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const float centre = depth[index(x, y, width)];
            if (std::isnan(centre))
                continue;
            double sum = 0.;
            double weightSum = 0.;
            for (int v = std::max(y - kBilateralRadius, 0); v <= std::min(y + kBilateralRadius, height - 1); ++v) {
                for (int u = std::max(x - kBilateralRadius, 0); u <= std::min(x + kBilateralRadius, width - 1); ++u) {
                    const float d = depth[index(u, v, width)];
                    if (std::isnan(d))
                        continue;
                    const double difference = static_cast<double>(d) - centre;
                    const double weight = std::exp(-((u - x) * (u - x) + (v - y) * (v - y)) * spatialFactor -
                                                   difference * difference * rangeFactor);
                    sum += weight * d;
                    weightSum += weight;
                }
            }
            filtered[index(x, y, width)] = static_cast<float>(sum / weightSum);
        }
    }
    return filtered;
}

std::vector<float> downsampleDepth(std::span<const float> fine, int fineWidth, int fineHeight)
{
    const int width = fineWidth / 2;
    const int height = fineHeight / 2;
    std::vector<float> coarse(static_cast<std::size_t>(width * height), kNaN);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const float centre = fine[index(2 * x, 2 * y, fineWidth)];
            double sum = 0.;
            double weightSum = 0.;
            for (int dv = -2; dv <= 2; ++dv) {
                for (int du = -2; du <= 2; ++du) {
                    const int u = 2 * x + du;
                    const int v = 2 * y + dv;
                    if (u < 0 || u >= fineWidth || v < 0 || v >= fineHeight)
                        continue;
                    const float d = fine[index(u, v, fineWidth)];
                    if (std::fabs(d - centre) <= kPyramidDepthBand) {
                        const double weight = binomial(du) * binomial(dv);
                        sum += weight * d;
                        weightSum += weight;
                    }
                }
            }
            if (weightSum > 0.)
                coarse[index(x, y, width)] = static_cast<float>(sum / weightSum);
        }
    }
    return coarse;
}

HostMaps vertexNormalMaps(std::span<const float> depth, const Intrinsics& level)
{
    HostMaps maps(level.width, level.height);
    const float maxSlope = std::tan(kMaxSurfaceSlopeDeg * std::numbers::pi_v<float> / 180.f);
    const float maxSlopeX = maxSlope / level.fx;
    const float maxSlopeY = maxSlope / level.fy;
    const float noiseFactor = 3.f * kDepthNoiseCoefficient;
    const auto at = [&](int x, int y) { return depth[index(x, y, level.width)]; };
    for (int y = 0; y < level.height; ++y) {
        for (int x = 0; x < level.width; ++x) {
            const std::size_t i = index(x, y, level.width);
            const float z = at(x, y);
            maps.setVertex(i, backproject(x, y, z, level).cast<float>());
            if (x == 0 || y == 0 || x == level.width - 1 || y == level.height - 1)
                continue;
            const float left = at(x - 1, y);
            const float right = at(x + 1, y);
            const float up = at(x, y - 1);
            const float down = at(x, y + 1);
            const float noise = noiseFactor * z * z;
            const float maxStepX = z * maxSlopeX + noise;
            const float maxStepY = z * maxSlopeY + noise;
            if (!(std::fabs(right - z) <= maxStepX && std::fabs(z - left) <= maxStepX &&
                  std::fabs(down - z) <= maxStepY && std::fabs(z - up) <= maxStepY))
                continue;
            const Eigen::Vector3d dx = backproject(x + 1, y, right, level) - backproject(x - 1, y, left, level);
            const Eigen::Vector3d dy = backproject(x, y + 1, down, level) - backproject(x, y - 1, up, level);
            maps.setNormal(i, dx.cross(dy).normalized().cast<float>());
        }
    }
    return maps;
}

HostMaps downsampleModel(const HostMaps& fine)
{
    HostMaps coarse(fine.width / 2, fine.height / 2);
    for (int y = 0; y < coarse.height; ++y) {
        for (int x = 0; x < coarse.width; ++x) {
            const std::size_t centre = index(2 * x, 2 * y, fine.width);
            const float centreDepth = std::isnan(fine.normal(centre).x()) ? kNaN : fine.vertex(centre).z();
            Eigen::Vector3d vertexSum = Eigen::Vector3d::Zero();
            Eigen::Vector3d normalSum = Eigen::Vector3d::Zero();
            double weightSum = 0.;
            for (int dv = -2; dv <= 2; ++dv) {
                for (int du = -2; du <= 2; ++du) {
                    const int u = 2 * x + du;
                    const int v = 2 * y + dv;
                    if (u < 0 || u >= fine.width || v < 0 || v >= fine.height)
                        continue;
                    const std::size_t j = index(u, v, fine.width);
                    const Eigen::Vector3f vertex = fine.vertex(j);
                    const Eigen::Vector3f normal = fine.normal(j);
                    if (std::fabs(vertex.z() - centreDepth) <= kPyramidDepthBand && !std::isnan(normal.x())) {
                        const double weight = binomial(du) * binomial(dv);
                        vertexSum += weight * vertex.cast<double>();
                        normalSum += weight * normal.cast<double>();
                        weightSum += weight;
                    }
                }
            }
            if (weightSum > 0.) {
                const std::size_t i = index(x, y, coarse.width);
                coarse.setVertex(i, (vertexSum / weightSum).cast<float>());
                coarse.setNormal(i, normalSum.normalized().cast<float>());
            }
        }
    }
    return coarse;
}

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
