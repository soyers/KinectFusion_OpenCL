#pragma once

#include <Eigen/Core>

#include "kinfu/icp_solver.hpp"

// CPU reference implementations of the tracking kernels, written for clarity and computed in double.
namespace kinfu::test::reference {

// Adds the contribution of the correspondence of v with the model point vm and normal nm to sums
// (all entries but ICP_VALID).
void accumulate(IcpSums& sums, const Eigen::Vector3d& v, const Eigen::Vector3d& vm, const Eigen::Vector3d& nm);

} // namespace kinfu::test::reference
