#pragma once

#include <cstdint>

namespace kinfu {

// The settings of the ICP. They need no OpenCL, so that the settings of the reconstruction can hold
// them without including it.

// The solver and status rules of the ICP, see IcpSolver
struct IcpSolverSettings {
    // Eigen-directions of the scaled system with eigenvalue <= degeneracyThreshold * lambda_max
    // are not updated. A plane z = L whose model normals scatter by sigma [rad] per axis,
    // n = (a, b, 1) up to normalization with a, b ~ N(0, sigma^2), has the scaled Jacobian rows
    // (y/L - b, a - x/L, (x b - y a)/L, a, b, 1). Per point, lambda_max is about 1 (motion along
    // the normal), the two in-plane translations get about sigma^2 and the rotation about the
    // normal E[x^2 + y^2] / L^2 sigma^2, about 0.2 sigma^2 for a plane filling the Kinect's
    // field of view. Hence 1e-4 freezes that rotation below about 1.3 deg of scatter, but the
    // in-plane translations only below about 0.55 deg; in between, the translations are updated
    // from the normal noise. It keeps a weakly but validly constrained scene with an eigenvalue
    // ratio of about 1.2e-4 fully constrained.
    double degeneracyThreshold = 1e-4;
    // A level needs at least max(minInliers, minInlierFraction * pixels) inliers.
    std::int64_t minInliers = 64;
    double minInlierFraction = 0.01;
    // Plausibility of the per-frame motion and of the level-0 inlier ratio.
    double maxTranslation = 0.15; // [m]
    double maxRotationDeg = 15.;
    double minInlierRatio = 0.1;
};

} // namespace kinfu
