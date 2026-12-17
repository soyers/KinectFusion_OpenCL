// Tests of the pose helpers of the library. They do not need an OpenCL device.
#include <limits>

#include <Eigen/Geometry>
#include <gtest/gtest.h>

#include "kinfu/pose.hpp"

namespace kinfu::test {
namespace {

Eigen::Isometry3d pose(const Eigen::Vector3d& axis, double angle, const Eigen::Vector3d& translation)
{
    Eigen::Isometry3d result = Eigen::Isometry3d::Identity();
    result.linear() = Eigen::AngleAxisd(angle, axis.normalized()).toRotationMatrix();
    result.translation() = translation;
    return result;
}

// Largest deviation of R^T R from the identity
double orthonormalityError(const Eigen::Matrix3d& r)
{
    return (r.transpose() * r - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff();
}

const double kNaN = std::numeric_limits<double>::quiet_NaN();
const double kInfinity = std::numeric_limits<double>::infinity();

} // namespace

TEST(Pose, NearestRotationKeepsARotation)
{
    const Eigen::Matrix3d rotation = pose({1., -2., 0.5}, 0.7, Eigen::Vector3d::Zero()).linear();
    EXPECT_LT((nearestRotation(rotation) - rotation).cwiseAbs().maxCoeff(), 1e-15);
}

TEST(Pose, NearestRotationOrthonormalizesADisturbedRotation)
{
    const Eigen::Matrix3d rotation = pose({0.3, 1., -0.2}, 2.5, Eigen::Vector3d::Zero()).linear();
    Eigen::Matrix3d disturbed = rotation;
    disturbed(0, 1) += 1e-6;
    disturbed(2, 0) -= 2e-6;
    disturbed(1, 1) *= 1. + 1e-6;
    ASSERT_GT(orthonormalityError(disturbed), 1e-7);

    const Eigen::Matrix3d nearest = nearestRotation(disturbed);
    EXPECT_LT(orthonormalityError(nearest), 1e-15);
    EXPECT_NEAR(nearest.determinant(), 1., 1e-15);
    EXPECT_LT((nearest - rotation).cwiseAbs().maxCoeff(), 3e-6);
}

TEST(Pose, NearestRotationOfAReflectionIsARotation)
{
    // Q diag(3, 2, -1) Q^T is nearest to the identity: the rotation reverses the direction of the
    // smallest singular value, U V^T would be the reflection Q diag(1, 1, -1) Q^T
    const Eigen::Matrix3d q = pose({1., 2., -0.5}, 0.9, Eigen::Vector3d::Zero()).linear();
    const Eigen::Matrix3d m = q * Eigen::Vector3d(3., 2., -1.).asDiagonal() * q.transpose();
    EXPECT_LT((nearestRotation(m) - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff(), 1e-14) << nearestRotation(m);

    // All singular values of a reflection are 1, every rotation that reverses one of them is nearest
    const Eigen::Matrix3d nearest = nearestRotation(Eigen::Vector3d(1., 1., -1.).asDiagonal());
    EXPECT_LT(orthonormalityError(nearest), 1e-15);
    EXPECT_NEAR(nearest.determinant(), 1., 1e-15);
}

TEST(Pose, NearestRotationOfAMatrixThatIsNotFiniteIsNaN)
{
    // Eigen's SVD does not compute U and V of such a matrix, U V^T was finite garbage
    for (const double value : {kNaN, kInfinity}) {
        Eigen::Matrix3d m = pose({1., 0., 1.}, 0.4, Eigen::Vector3d::Zero()).linear();
        m(1, 2) = value;
        EXPECT_TRUE(nearestRotation(m).array().isNaN().all()) << value << '\n'
                                                              << nearestRotation(m);

        Eigen::Isometry3d b = Eigen::Isometry3d::Identity();
        b.linear()(2, 0) = value;
        EXPECT_TRUE(compose(Eigen::Isometry3d::Identity(), b).linear().array().isNaN().all()) << value;
        EXPECT_FALSE(isRigid(compose(Eigen::Isometry3d::Identity(), b))) << value;
    }
}

TEST(Pose, ComposeIsTheProductWithARotation)
{
    const Eigen::Isometry3d a = pose({0., 1., 0.}, 0.3, {1., 2., 3.});
    const Eigen::Isometry3d b = pose({1., 1., 0.}, -1.2, {-0.5, 0.25, 2.});
    const Eigen::Isometry3d product = compose(a, b);
    EXPECT_LT((product.matrix() - (a * b).matrix()).cwiseAbs().maxCoeff(), 1e-15);

    // A pose accumulated over many frames stays rigid
    const Eigen::Isometry3d motion = pose({0.2, -1., 0.4}, 0.01, {0.001, -0.002, 0.003});
    Eigen::Isometry3d accumulated = Eigen::Isometry3d::Identity();
    accumulated.linear()(0, 0) += 1e-9; // rounding a rotation to float would disturb it by up to 6e-8
    for (int frame = 0; frame < 1000; ++frame)
        accumulated = compose(accumulated, motion);
    EXPECT_LT(orthonormalityError(accumulated.linear()), 1e-14);
}

TEST(Pose, IsRigidOnlyForFiniteRotationsAndTranslations)
{
    const Eigen::Isometry3d rigid = pose({0.3, 1., -0.2}, 2.5, {1., -2., 3.});
    EXPECT_TRUE(isRigid(rigid));
    EXPECT_TRUE(isRigid(Eigen::Isometry3d::Identity()));
    // A rotation rounded to float, like the poses of the synthetic scene of the tests
    Eigen::Isometry3d rounded = rigid;
    rounded.linear() = rigid.linear().cast<float>().cast<double>();
    EXPECT_TRUE(isRigid(rounded));

    const auto changed = [&rigid](auto change) {
        Eigen::Isometry3d result = rigid;
        change(result);
        return result;
    };
    EXPECT_FALSE(isRigid(changed([](Eigen::Isometry3d& p) { p.translation().y() = kNaN; })));
    EXPECT_FALSE(isRigid(changed([](Eigen::Isometry3d& p) { p.translation().z() = kInfinity; })));
    EXPECT_FALSE(isRigid(changed([](Eigen::Isometry3d& p) { p.linear()(1, 0) = kNaN; })));
    EXPECT_FALSE(isRigid(changed([](Eigen::Isometry3d& p) { p.linear().setZero(); })));
    EXPECT_FALSE(isRigid(changed([](Eigen::Isometry3d& p) { p.linear() *= 1.01; })));
    EXPECT_FALSE(isRigid(changed([](Eigen::Isometry3d& p) { p.linear()(0, 1) += 1e-5; })));
    // A reflection is orthonormal
    EXPECT_FALSE(isRigid(changed([](Eigen::Isometry3d& p) { p.linear().col(2) *= -1.; })));
}

} // namespace kinfu::test
