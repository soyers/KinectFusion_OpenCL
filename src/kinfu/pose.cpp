#include "kinfu/pose.hpp"

#include <limits>

#include <Eigen/LU>
#include <Eigen/SVD>

namespace kinfu {

Eigen::Matrix3d nearestRotation(const Eigen::Matrix3d& m)
{
    // JacobiSVD does not compute U and V of a matrix that is not finite, it leaves them uninitialized
    if (!m.allFinite())
        return Eigen::Matrix3d::Constant(std::numeric_limits<double>::quiet_NaN());
    const Eigen::JacobiSVD<Eigen::Matrix3d> svd(m, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d u = svd.matrixU();
    Eigen::Matrix3d rotation = u * svd.matrixV().transpose();
    // U V^T is a reflection if m is: the nearest rotation reverses the direction of the smallest
    // singular value instead (JacobiSVD sorts them in decreasing order)
    if (rotation.determinant() < 0.) {
        u.col(2) = -u.col(2);
        rotation = u * svd.matrixV().transpose();
    }
    return rotation;
}

Eigen::Isometry3d compose(const Eigen::Isometry3d& a, const Eigen::Isometry3d& b)
{
    Eigen::Isometry3d result = a * b;
    result.linear() = nearestRotation(result.linear());
    return result;
}

bool isRigid(const Eigen::Isometry3d& pose)
{
    // Tested first: maxCoeff() need not return NaN for a matrix that contains NaN
    if (!pose.matrix().allFinite())
        return false;
    const Eigen::Matrix3d r = pose.linear();
    return (r.transpose() * r - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff() <= 1e-6 && r.determinant() > 0.;
}

} // namespace kinfu
