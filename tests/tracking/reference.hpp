#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "host_maps.hpp"
#include "kinfu/icp_solver.hpp"
#include "kinfu/intrinsics.hpp"

// CPU reference implementations of the tracking kernels, written for clarity and computed in
// double. Decisions that depend on thresholds (validity, data association) are made in float with
// the kernels' expressions, so that results agree exactly as long as the inputs stay away from the
// thresholds.
namespace kinfu::test::reference {

// Adds the contribution of the correspondence of v with the model point vm and normal nm to sums
// (all entries but ICP_VALID).
void accumulate(IcpSums& sums, const Eigen::Vector3d& v, const Eigen::Vector3d& vm, const Eigen::Vector3d& nm);

// Sums of icp_reduce for one level at T_prev_camera.
[[nodiscard]] IcpSums icpSums(const HostMaps& current, const HostMaps& model, const Intrinsics& level,
                              const Eigen::Isometry3d& T_prev_camera, float maxDistance, float maxAngleDeg);

} // namespace kinfu::test::reference
