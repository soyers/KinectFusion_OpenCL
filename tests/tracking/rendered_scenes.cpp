#include "rendered_scenes.hpp"

#include <cmath>
#include <cstddef>
#include <limits>

namespace kinfu::test {

Intrinsics toKinfu(const synthetic::Intrinsics& intrinsics)
{
    return {intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy, intrinsics.width, intrinsics.height};
}

Eigen::Isometry3d toIsometry(const Eigen::Matrix4f& pose)
{
    return Eigen::Isometry3d(pose.cast<double>());
}

std::vector<std::uint16_t> rawDepth(const cv::Mat& depth)
{
    constexpr float kMaxDepth = static_cast<float>(std::numeric_limits<std::uint16_t>::max()) / kTumDepthScale;
    std::vector<std::uint16_t> raw;
    raw.reserve(depth.total());
    for (int v = 0; v < depth.rows; ++v) {
        for (int u = 0; u < depth.cols; ++u) {
            const float z = depth.at<float>(v, u);
            raw.push_back(z > 0.f && z < kMaxDepth ? static_cast<std::uint16_t>(std::lround(z * kTumDepthScale)) : 0);
        }
    }
    return raw;
}

DepthFrameView tumDepthFrame(std::span<const std::uint16_t> raw, const Intrinsics& intrinsics)
{
    return {raw, kTumDepthScale, {}, intrinsics.width, intrinsics.height};
}

HostMaps modelMaps(const synthetic::Rendering& rendering, const Intrinsics& intrinsics)
{
    HostMaps maps(intrinsics.width, intrinsics.height);
    for (int v = 0; v < intrinsics.height; ++v) {
        for (int u = 0; u < intrinsics.width; ++u) {
            const float z = rendering.depth.at<float>(v, u);
            if (std::isnan(z))
                continue;
            const auto i = static_cast<std::size_t>(v * intrinsics.width + u);
            const double depth = z;
            maps.setVertex(i, Eigen::Vector3d((u - static_cast<double>(intrinsics.cx)) / intrinsics.fx * depth,
                                              (v - static_cast<double>(intrinsics.cy)) / intrinsics.fy * depth, depth)
                                  .cast<float>());
            const cv::Vec3f n = rendering.normals.at<cv::Vec3f>(v, u);
            maps.setNormal(i, Eigen::Vector3f(n[0], n[1], n[2]));
        }
    }
    return maps;
}

} // namespace kinfu::test
