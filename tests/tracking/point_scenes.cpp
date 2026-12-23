#include "point_scenes.hpp"

#include <cmath>
#include <numbers>

#include "kernels/icp_layout.h"
#include "normal_sampler.hpp"
#include "reference.hpp"

namespace kinfu::test {
namespace {

double radians(double degrees) { return degrees * std::numbers::pi / 180.; }

} // namespace

PointScene planePoints(double depth, double halfWidth, double halfHeight, int nx, int ny)
{
    PointScene points;
    for (int i = 0; i < nx; ++i)
        for (int j = 0; j < ny; ++j)
            points.push_back({{-halfWidth + 2. * halfWidth * i / (nx - 1),
                               -halfHeight + 2. * halfHeight * j / (ny - 1), depth},
                              Eigen::Vector3d::UnitZ()});
    return points;
}

PointScene sphereCapPoints(const Eigen::Vector3d& center, double radius, const Eigen::Vector3d& axis,
                           double halfAngleDeg, int rings, int segments)
{
    const Eigen::Vector3d a = axis.normalized();
    const Eigen::Vector3d e1 = a.unitOrthogonal();
    const Eigen::Vector3d e2 = a.cross(e1);
    PointScene points;
    for (int ring = 0; ring <= rings; ++ring) {
        const double polar = radians(halfAngleDeg) * ring / rings;
        const int count = ring == 0 ? 1 : segments;
        for (int s = 0; s < count; ++s) {
            const double azimuth = 2. * std::numbers::pi * s / count;
            const Eigen::Vector3d d =
                std::cos(polar) * a + std::sin(polar) * (std::cos(azimuth) * e1 + std::sin(azimuth) * e2);
            points.push_back({center + radius * d, -d});
        }
    }
    return points;
}

PointScene planeAndSpheres()
{
    const Eigen::Vector3d large(0., 0., 1.5);
    const Eigen::Vector3d small(0.35, -0.2, 1.7);
    PointScene points = planePoints(2., 1., 0.8, 41, 33);
    for (const SurfacePoint& p : sphereCapPoints(large, 0.3, -large, 70., 12, 36))
        points.push_back(p);
    for (const SurfacePoint& p : sphereCapPoints(small, 0.12, -small, 70., 8, 24))
        points.push_back(p);
    return points;
}

PointScene weaklyConstrainedScene()
{
    const Eigen::Vector3d large(0., 0., 1.5);
    const Eigen::Vector3d small(0.35, -0.2, 1.7);
    PointScene points = planePoints(2., 1., 0.8, 41, 33);
    for (const SurfacePoint& p : sphereCapPoints(small, 0.12, -small, 70., 8, 24))
        points.push_back(p);
    // 37 points around the direction 60 deg from the large sphere's camera-facing pole.
    const Eigen::Vector3d side(-std::sin(radians(60.)), 0., -std::cos(radians(60.)));
    for (const SurfacePoint& p : sphereCapPoints(large, 0.3, side, 10., 3, 12))
        points.push_back(p);
    return points;
}

PointScene noisyPlane()
{
    PointScene plane = planePoints(1.5, 0.9, 0.7, 60, 45);
    synthetic::NormalSampler noise(7);
    const double sigma = radians(0.5);
    for (SurfacePoint& p : plane) {
        // Two statements: the evaluation order of constructor arguments differs between compilers.
        const double x = sigma * noise();
        p.normal = Eigen::Vector3d(x, sigma * noise(), 1.).normalized();
    }
    return plane;
}

IcpSystem exactSystem(const PointScene& model, const Eigen::Isometry3d& T_true, const Eigen::Isometry3d& estimate)
{
    const Eigen::Isometry3d currentFromModel = T_true.inverse();
    IcpSums sums{};
    for (const SurfacePoint& p : model)
        reference::accumulate(sums, estimate * (currentFromModel * p.position), p.position, p.normal);
    sums[ICP_VALID] = static_cast<double>(model.size());
    return IcpSystem::fromSums(sums);
}

Eigen::Isometry3d motion(const Eigen::Vector3d& axis, double angleDeg, const Eigen::Vector3d& translation)
{
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.linear() = Eigen::AngleAxisd(radians(angleDeg), axis.normalized()).toRotationMatrix();
    pose.translation() = translation;
    return pose;
}

PoseError poseError(const Eigen::Isometry3d& estimate, const Eigen::Isometry3d& truth)
{
    const Eigen::Isometry3d error = truth.inverse() * estimate;
    return {error.translation().norm(), Eigen::AngleAxisd(error.linear()).angle() * 180. / std::numbers::pi};
}

} // namespace kinfu::test
