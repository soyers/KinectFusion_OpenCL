#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include <Eigen/Geometry>

#include "host_maps.hpp"
#include "kinfu/depth_frame.hpp"
#include "kinfu/intrinsics.hpp"
#include "synthetic_scene.hpp"

// Inputs of the tracking components rendered from the analytic synthetic scene.
namespace kinfu::test {

// Depth units per metre of TUM depth images.
inline constexpr float kTumDepthScale = 5000.f;

[[nodiscard]] Intrinsics toKinfu(const synthetic::Intrinsics& intrinsics);

// Camera-to-scene pose in double.
[[nodiscard]] Eigen::Isometry3d toIsometry(const Eigen::Matrix4f& pose);

// Raw TUM depth image, round(5000 z), with 0 where the depth is invalid.
[[nodiscard]] std::vector<std::uint16_t> rawDepth(const cv::Mat& depth);

// The raw TUM depth image raw of an image of the size of intrinsics as a frame without colors, for
// InputFrame::upload. raw must outlive the frame.
[[nodiscard]] DepthFrameView tumDepthFrame(std::span<const std::uint16_t> raw, const Intrinsics& intrinsics);

// Level-0 vertex and normal maps as the raycast of a perfect model predicts them: vertices
// back-projected from the rendered depth, analytic normals.
[[nodiscard]] HostMaps modelMaps(const synthetic::Rendering& rendering, const Intrinsics& intrinsics);

} // namespace kinfu::test
