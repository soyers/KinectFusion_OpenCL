#include "kinfu/icp_solver.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

#include <Eigen/Eigenvalues>

#include "kernels/icp_layout.h"

namespace kinfu {

static_assert(kIcpLayoutSize == ICP_LAYOUT_SIZE, "kIcpLayoutSize must match icp_layout.h");

IcpSystem IcpSystem::fromSums(const IcpSums& sums)
{
    IcpSystem system{};
    std::size_t k = ICP_A;
    for (Eigen::Index i = 0; i < 6; ++i) {
        for (Eigen::Index j = i; j < 6; ++j)
            system.A(i, j) = system.A(j, i) = sums[k++];
        system.b(i) = sums[ICP_B + static_cast<std::size_t>(i)];
    }
    system.squaredResidualSum = sums[ICP_RESIDUAL_SQUARED];
    system.inliers = sums[ICP_INLIERS];
    system.depthSum = sums[ICP_DEPTH];
    system.validPoints = sums[ICP_VALID];
    return system;
}

double requiredInliers(const IcpSolverSettings& settings, std::int64_t pixels)
{
    return std::max(static_cast<double>(settings.minInliers), settings.minInlierFraction * static_cast<double>(pixels));
}

IcpSolver::IcpSolver(const IcpSolverSettings& settings) : settings_(settings) {}

IcpStep IcpSolver::solve(const IcpSystem& system, std::int64_t pixels) const
{
    IcpStep step{TrackingStatus::Ok, Vector6d::Zero(), 0., 0, 0.};
    if (!(system.inliers >= requiredInliers(settings_, pixels))) {
        step.status = TrackingStatus::NotEnoughCorrespondences;
        return step;
    }
    if (!system.A.allFinite() || !system.b.allFinite() || !std::isfinite(system.depthSum)) {
        step.status = TrackingStatus::Diverged;
        return step;
    }

    const double meanDepth = system.depthSum / system.inliers;
    Vector6d scaleInverse;
    scaleInverse << 1. / meanDepth, 1. / meanDepth, 1. / meanDepth, 1., 1., 1.;
    const Matrix6d scaledA = scaleInverse.asDiagonal() * system.A * scaleInverse.asDiagonal();
    const Vector6d scaledB = scaleInverse.asDiagonal() * system.b;

    // Eigenvalues in increasing order. Directions with lambda_i <= threshold * lambda_max are
    // too weakly constrained by the data, so their update would be dominated by noise.
    const Eigen::SelfAdjointEigenSolver<Matrix6d> eigen(scaledA);
    if (eigen.info() != Eigen::Success) {
        step.status = TrackingStatus::Diverged;
        return step;
    }
    const Vector6d& lambda = eigen.eigenvalues();
    const double lambdaMax = lambda(5);
    Vector6d y = Vector6d::Zero();
    for (Eigen::Index i = 0; i < 6; ++i) {
        if (lambda(i) > settings_.degeneracyThreshold * lambdaMax) {
            const auto q = eigen.eigenvectors().col(i);
            y += q.dot(scaledB) / lambda(i) * q;
            ++step.constrainedDirections;
        }
    }
    step.minEigenvalueRatio = lambdaMax > 0. ? lambda(0) / lambdaMax : 0.;

    const Vector6d x = scaleInverse.asDiagonal() * y;
    if (!x.allFinite()) {
        step.status = TrackingStatus::Diverged;
        return step;
    }
    step.x = x;
    step.displacement = y.norm();
    return step;
}

TrackingStatus IcpSolver::checkPlausibility(const Eigen::Isometry3d& T_prev_camera,
                                            const IcpSystem& level0) const
{
    const double angle = Eigen::AngleAxisd(T_prev_camera.linear()).angle();
    const double maxAngle = settings_.maxRotationDeg * std::numbers::pi / 180.;
    if (!(T_prev_camera.translation().norm() <= settings_.maxTranslation && angle <= maxAngle))
        return TrackingStatus::Implausible;
    if (!(level0.inliers >= settings_.minInlierRatio * level0.validPoints))
        return TrackingStatus::Implausible;
    return TrackingStatus::Ok;
}

} // namespace kinfu
