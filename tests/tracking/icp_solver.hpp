#pragma once

#include <array>
#include <cstdint>

#include <Eigen/Core>

#include "kernels/icp_layout.h"
#include "kinfu/icp_settings.hpp"
#include "kinfu/tracking_status.hpp"
#include "se3.hpp"

namespace kinfu::test {

using Matrix6d = Eigen::Matrix<double, 6, 6>;

// Sums of the per-pixel contributions of one ICP iteration in the layout of kernels/icp_layout.h
using IcpSums = std::array<double, ICP_LAYOUT_SIZE>;

// Normal equations A x = b of one Gauss-Newton step for the increment x = (omega, tau) of
// T_prev_camera (see applyIncrement), with the statistics accumulated alongside.
struct IcpSystem {
    Matrix6d A;
    Vector6d b;
    double squaredResidualSum; // sum of r^2 over the inliers [m^2]
    double inliers;
    double depthSum;    // sum of the inliers' depths [m]
    double validPoints; // current points with valid vertex and normal

    [[nodiscard]] static IcpSystem fromSums(const IcpSums& sums);
};

struct IcpStep {
    TrackingStatus status;
    Vector6d x;                // (omega, tau); zero unless status is Ok
    double displacement;       // |S x| [m], see IcpSolver; zero unless status is Ok
    int constrainedDirections; // eigen-directions of the scaled system that were updated
    double minEigenvalueRatio; // lambda_min / lambda_max of the scaled system
};

// The reference of the solver of the ICP (icp_solve in kernels/icp.cl): the same method, in double
// and with the eigen decomposition of Eigen.
//
// The rotation block of A has units of m^2, the translation block is dimensionless. Scaling
// with the mean inlier depth L, S = diag(L, L, L, 1, 1, 1), A_s = S^-1 A S^-1 and
// b_s = S^-1 b, makes the eigenvalues comparable: the unknown S x = (L omega, tau) is the
// displacement at the scene's depth for both blocks. The update is the solution of
// A_s y = b_s restricted to the well-constrained eigen-directions, x = S^-1 y.
class IcpSolver {
public:
    explicit IcpSolver(const IcpSolverSettings& settings);

    // One Gauss-Newton step on a pyramid level with the given number of pixels. Statuses:
    // NotEnoughCorrespondences for too few inliers, Diverged for a non-finite A, b or x.
    [[nodiscard]] IcpStep solve(const IcpSystem& system, std::int64_t pixels) const;

private:
    IcpSolverSettings settings_;
};

} // namespace kinfu::test
