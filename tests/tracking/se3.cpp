#include "se3.hpp"

#include "kinfu/pose.hpp"

namespace kinfu::test {

Eigen::Isometry3d applyIncrement(const Vector6d& x, const Eigen::Isometry3d& pose)
{
    const Eigen::Vector3d omega = x.head<3>();
    const double angle = omega.norm();
    // Tested for zero rather than for a positive angle, so that a NaN angle gives a NaN rotation
    const Eigen::Matrix3d rotation = angle == 0. ? Eigen::Matrix3d::Identity()
                                                 : Eigen::AngleAxisd(angle, omega / angle).toRotationMatrix();
    Eigen::Isometry3d result = Eigen::Isometry3d::Identity();
    // Removes the drift of repeated products from SO(3)
    result.linear() = nearestRotation(rotation * pose.linear());
    result.translation() = rotation * pose.translation() + x.tail<3>();
    return result;
}

} // namespace kinfu::test
