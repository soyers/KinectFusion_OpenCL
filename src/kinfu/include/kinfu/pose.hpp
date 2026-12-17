#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace kinfu {

// Camera poses are rigid transformations in double precision, named T_a_b for the transformation of
// frame b coordinates into frame a coordinates (e.g. T_volume_camera). They are converted to float
// only for the kernels, so that rounding does not accumulate over the frames of a sequence.

// The rotation closest to m in the Frobenius norm: U diag(1, 1, det(U V^T)) V^T of its singular value
// decomposition m = U S V^T, a rotation (det +1) also for a reflection. NaN if m is not finite.
[[nodiscard]] Eigen::Matrix3d nearestRotation(const Eigen::Matrix3d& m);

// The transformation a b with its rotation re-orthonormalized (nearestRotation): repeated products
// of rotations drift off SO(3) by rounding. Its rotation is NaN if a or b is not finite.
[[nodiscard]] Eigen::Isometry3d compose(const Eigen::Isometry3d& a, const Eigen::Isometry3d& b);

} // namespace kinfu
