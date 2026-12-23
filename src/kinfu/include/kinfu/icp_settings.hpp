#pragma once

#include <array>
#include <cstdint>

namespace kinfu {

// The settings of the ICP. They need no OpenCL, so that the settings of the reconstruction can hold
// them without including it.

// Number of pyramid levels used for tracking; level 0 has the full image resolution.
inline constexpr int kPyramidLevels = 3;

// The rules of the host side of the ICP: the solution of the normal equations of an iteration and the
// status of a result. Icp rejects values outside the ranges in brackets, and NaN.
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
    // ratio of about 1.2e-4 fully constrained. [0, 1)
    double degeneracyThreshold = 1e-4;
    // A level needs at least max(minInliers, minInlierFraction * pixels) inliers.
    std::int64_t minInliers = 64;    // [1, ...)
    double minInlierFraction = 0.01; // [0, 1]
    // Plausibility of the per-frame motion and of the level-0 inlier ratio.
    double maxTranslation = 0.15; // [m], positive and finite
    double maxRotationDeg = 15.;  // (0, 180]
    // [0, 1], of the valid points of the frame. Pipeline::processFrame also judges by it whether a model
    // is large enough to track the frames of the sequence.
    double minInlierRatio = 0.1;
};

struct IcpSettings {
    // Gauss-Newton iterations per pyramid level (index = level, 0 is the finest).
    std::array<int, kPyramidLevels> iterations{10, 5, 4};
    float maxDistance = 0.10f; // correspondences farther apart are rejected [m]
    float maxAngleDeg = 20.f;  // correspondences whose normals differ more are rejected
    // A level ends early once an update moves the scene by less than minUpdate, that is once the
    // displacement |S x| of the update x = (omega, tau) at the mean inlier depth L is smaller, with
    // S = diag(L, L, L, 1, 1, 1). On real sequences the updates do not vanish, because the
    // correspondences change between iterations; below 1e-5 m, further iterations no longer change
    // the tracked trajectory measurably (fr1/xyz and fr1/desk).
    double minUpdate = 1e-5; // [m], non-negative and finite
    IcpSolverSettings solver{};
};

} // namespace kinfu
