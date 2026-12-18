#pragma once

#include <span>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "host_maps.hpp"
#include "kinfu/icp_solver.hpp"
#include "kinfu/intrinsics.hpp"

// CPU reference implementations of the tracking kernels, the preprocessing and the ICP, written for
// clarity and computed in double. Decisions that depend on thresholds (validity, depth bands,
// discontinuities, data association) are made in float with the kernels' expressions, so that
// results agree exactly as long as the inputs stay away from the thresholds.
namespace kinfu::test::reference {

[[nodiscard]] std::vector<float> bilateralFilter(std::span<const float> depth, int width, int height);

// Next coarser level of a depth pyramid (Intrinsics::level halves the size).
[[nodiscard]] std::vector<float> downsampleDepth(std::span<const float> fine, int fineWidth, int fineHeight);

[[nodiscard]] HostMaps vertexNormalMaps(std::span<const float> depth, const Intrinsics& level);

// Next coarser level of the model's vertex and normal maps.
[[nodiscard]] HostMaps downsampleModel(const HostMaps& fine);

// Adds the contribution of the correspondence of v with the model point vm and normal nm to sums
// (all entries but ICP_VALID).
void accumulate(IcpSums& sums, const Eigen::Vector3d& v, const Eigen::Vector3d& vm, const Eigen::Vector3d& nm);

// Sums of icp_reduce for one level at T_prev_camera.
[[nodiscard]] IcpSums icpSums(const HostMaps& current, const HostMaps& model, const Intrinsics& level,
                              const Eigen::Isometry3d& T_prev_camera, float maxDistance, float maxAngleDeg);

} // namespace kinfu::test::reference
