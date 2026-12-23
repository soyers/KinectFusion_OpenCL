#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace kinfu::test {

using Vector6d = Eigen::Matrix<double, 6, 1>;

// Applies an ICP increment x = (omega, tau) from the left: R <- Exp(omega) R and
// t <- Exp(omega) t + tau, i.e. pose <- [Exp(omega) | tau] pose, and re-orthonormalizes R
// (nearestRotation of pose.hpp). If x or pose is not finite, neither is the result. The reference of
// updatePose in kernels/icp.cl.
//
// This is the update the ICP linearization assumes: a point v = R p + t moves to
// Exp(omega) v + tau = v + omega x v + tau + O(|omega|^2), so the point-to-plane residual
// changes by -J x with J = [(v x n)^T, n^T]. The update t <- t + tau would instead move v by
// omega x (v - t) + tau, an error of omega x t in every step that slows down convergence.
[[nodiscard]] Eigen::Isometry3d applyIncrement(const Vector6d& x, const Eigen::Isometry3d& pose);

} // namespace kinfu::test
