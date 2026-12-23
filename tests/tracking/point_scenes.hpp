#pragma once

#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "icp_solver.hpp"

// Sampled analytic scenes with exact correspondences, for testing the ICP math without
// rendering, data association or a device.
namespace kinfu::test {

// A surface point in the model camera frame, with the unit normal pointing away from the camera.
struct SurfacePoint {
    Eigen::Vector3d position;
    Eigen::Vector3d normal;
};
using PointScene = std::vector<SurfacePoint>;

// nx x ny grid on the plane z = depth over [-halfWidth, halfWidth] x [-halfHeight, halfHeight].
[[nodiscard]] PointScene planePoints(double depth, double halfWidth, double halfHeight, int nx, int ny);

// Polar grid on the cap of a sphere around the direction axis: the point on the axis and rings
// of segments points up to halfAngle from it. Normals point into the sphere, i.e. away from the
// camera on its visible side.
[[nodiscard]] PointScene sphereCapPoints(const Eigen::Vector3d& center, double radius, const Eigen::Vector3d& axis,
                                         double halfAngleDeg, int rings, int segments);

// The plane at 2 m and the visible caps of a large and a small sphere in front of it; all six
// degrees of freedom are well constrained (scaled eigenvalue ratio about 3e-3).
[[nodiscard]] PointScene planeAndSpheres();

// The plane and the small sphere leave the rotation about the axis through the sphere centre
// along the plane normal unconstrained; a small cap of the large sphere constrains it weakly
// but validly: scaled eigenvalue ratio about 1.2e-4.
[[nodiscard]] PointScene weaklyConstrainedScene();

// A plane at 1.5 m whose normals scatter by 0.5 deg per axis: the motions in the plane are not
// observable, the scatter of the normals only makes them look weakly constrained, with scaled eigenvalue
// ratios below the default of IcpSolverSettings::degeneracyThreshold.
[[nodiscard]] PointScene noisyPlane();

// Normal equations at the estimate of T_prev_camera for exact correspondences: every model point
// is paired with the current point T_true^-1 p that it truly corresponds to.
[[nodiscard]] IcpSystem exactSystem(const PointScene& model, const Eigen::Isometry3d& T_true,
                                    const Eigen::Isometry3d& estimate);

// Rigid motion: rotation by angleDeg about axis, then translation.
[[nodiscard]] Eigen::Isometry3d motion(const Eigen::Vector3d& axis, double angleDeg,
                                       const Eigen::Vector3d& translation);

struct PoseError {
    double translation; // [m]
    double rotationDeg;
};
[[nodiscard]] PoseError poseError(const Eigen::Isometry3d& estimate, const Eigen::Isometry3d& truth);

} // namespace kinfu::test
