#pragma once

#include <numbers>

#include <Eigen/Geometry>

namespace kinfu {

// The angle of the rotation of the rigid transformation T [degrees]
[[nodiscard]] inline double rotationDeg(const Eigen::Isometry3d& T)
{
    return Eigen::AngleAxisd(T.linear()).angle() * 180. / std::numbers::pi;
}

// Whether the motion between the rigid poses a and b is at most maxTranslation [m] and maxRotationDeg
[[nodiscard]] inline bool isWithin(const Eigen::Isometry3d& a, const Eigen::Isometry3d& b, double maxTranslation,
                                   double maxRotationDeg)
{
    const Eigen::Isometry3d motion = a.inverse() * b;
    return motion.translation().norm() <= maxTranslation && rotationDeg(motion) <= maxRotationDeg;
}

} // namespace kinfu
