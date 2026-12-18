#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "kinfu/icp_solver.hpp"
#include "kinfu/se3.hpp"
#include "point_scenes.hpp"

namespace kinfu::test {
namespace {

using Update = std::function<Eigen::Isometry3d(const Vector6d&, const Eigen::Isometry3d&)>;

// Pixels of the pyramid level the point scene stands in for (1 % of them are 64 inliers).
constexpr std::int64_t kPixels = 6400;

Eigen::Matrix3d expSO3(const Eigen::Vector3d& omega)
{
    return Eigen::AngleAxisd(omega.norm(), omega.normalized()).toRotationMatrix();
}

// Gauss-Newton on exact correspondences of the plane-and-spheres scene, from the identity
// towards the truth; returns the translation error after each iteration.
std::vector<double> translationErrors(const Update& update, const Eigen::Isometry3d& truth, int iterations)
{
    const PointScene scene = planeAndSpheres();
    const IcpSolver solver({});
    Eigen::Isometry3d estimate = Eigen::Isometry3d::Identity();
    std::vector<double> errors;
    for (int i = 0; i < iterations; ++i) {
        const IcpStep step = solver.solve(exactSystem(scene, truth, estimate), kPixels);
        EXPECT_EQ(step.status, TrackingStatus::Ok);
        estimate = update(step.x, estimate);
        errors.push_back(poseError(estimate, truth).translation);
    }
    return errors;
}

const Eigen::Isometry3d kTruth = motion({3., -4., 2.}, 5.4, {0.04, -0.03, 0.05});

TEST(ApplyIncrement, RotatesFromTheLeftAndAddsTheTranslation)
{
    const Eigen::Isometry3d pose = motion({0.3, -1., 0.5}, 25., {0.4, -0.2, 1.1});
    Vector6d x;
    x << 0.02, -0.01, 0.03, 0.005, 0.01, -0.02;
    const Eigen::Isometry3d updated = applyIncrement(x, pose);
    const Eigen::Matrix3d rotation = expSO3(x.head<3>());
    EXPECT_TRUE(updated.linear().isApprox(rotation * pose.linear(), 1e-14));
    EXPECT_TRUE(updated.translation().isApprox(rotation * pose.translation() + x.tail<3>(), 1e-14));
}

TEST(ApplyIncrement, ZeroIncrementKeepsThePose)
{
    const Eigen::Isometry3d pose = motion({0.3, -1., 0.5}, 25., {0.4, -0.2, 1.1});
    EXPECT_TRUE(applyIncrement(Vector6d::Zero(), pose).isApprox(pose, 1e-15));
}

TEST(ApplyIncrement, KeepsTheRotationOrthonormal)
{
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    for (int i = 0; i < 100000; ++i) {
        Vector6d x;
        x << std::sin(i), std::cos(1.3 * i), std::sin(0.7 * i + 1.), 0., 0., 0.;
        pose = applyIncrement(0.05 * x, pose);
    }
    const Eigen::Matrix3d r = pose.linear();
    EXPECT_LT((r.transpose() * r - Eigen::Matrix3d::Identity()).norm(), 1e-14);
    EXPECT_NEAR(r.determinant(), 1., 1e-14);
}

// Like compose of pose.hpp, the update never turns input that is not finite into a finite pose
TEST(ApplyIncrement, IsNotFiniteForInputThatIsNotFinite)
{
    const Eigen::Isometry3d pose = motion({0.3, -1., 0.5}, 25., {0.4, -0.2, 1.1});
    const Vector6d small = Vector6d::Constant(0.01);
    for (const double value : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
        for (Eigen::Index i = 0; i < 6; ++i) {
            Vector6d x = small;
            x(i) = value;
            EXPECT_FALSE(applyIncrement(x, pose).matrix().allFinite()) << "x(" << i << ") = " << value;
        }
        Eigen::Isometry3d rotation = pose;
        rotation.linear()(1, 2) = value;
        EXPECT_TRUE(applyIncrement(small, rotation).linear().array().isNaN().all()) << value;
        Eigen::Isometry3d translation = pose;
        translation.translation().y() = value;
        EXPECT_FALSE(applyIncrement(small, translation).matrix().allFinite()) << value;
    }
}

TEST(GaussNewton, StaysAtTheFixedPoint)
{
    const IcpStep step = IcpSolver({}).solve(exactSystem(planeAndSpheres(), kTruth, kTruth), kPixels);
    ASSERT_EQ(step.status, TrackingStatus::Ok);
    const PoseError change = poseError(applyIncrement(step.x, kTruth), kTruth);
    EXPECT_LT(change.translation, 1e-6);
    EXPECT_LT(change.rotationDeg, 1e-6);
}

// Convergence rate oracle: with exact correspondences, Gauss-Newton with the update the
// linearization assumes converges quadratically: translation errors 8e-3, 6e-6, 1e-11 m. Wrong
// update formulas converge more slowly, t <- t + tau with 8e-3, 2e-4, 8e-8 m; the bound after
// three iterations tells them apart with a margin of about 80 on both sides.
constexpr double kThirdIterationBound = 1e-9;

TEST(GaussNewton, ConvergesQuadraticallyWithTheLeftUpdate)
{
    const std::vector<double> errors = translationErrors(applyIncrement, kTruth, 4);
    EXPECT_LT(errors[2], kThirdIterationBound) << errors[0] << " " << errors[1] << " " << errors[2];
    EXPECT_LT(errors[3], 1e-12);
}

TEST(GaussNewton, OracleRejectsWrongUpdateFormulas)
{
    const Update additiveTranslation = [](const Vector6d& x, const Eigen::Isometry3d& pose) {
        Eigen::Isometry3d result = pose;
        result.linear() = expSO3(x.head<3>()) * pose.linear();
        result.translation() += x.tail<3>();
        return result;
    };
    const Update rightRotation = [](const Vector6d& x, const Eigen::Isometry3d& pose) {
        Eigen::Isometry3d result = pose;
        result.linear() = pose.linear() * expSO3(x.head<3>());
        result.translation() += x.tail<3>();
        return result;
    };
    for (const Update& wrong : {additiveTranslation, rightRotation}) {
        const std::vector<double> errors = translationErrors(wrong, kTruth, 3);
        EXPECT_GT(errors[2], kThirdIterationBound) << errors[0] << " " << errors[1] << " " << errors[2];
    }
}

} // namespace
} // namespace kinfu::test
