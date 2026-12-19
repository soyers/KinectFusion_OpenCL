#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <vector>

#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <gtest/gtest.h>

#include "kinfu/icp_solver.hpp"
#include "kinfu/se3.hpp"
#include "normal_sampler.hpp"
#include "point_scenes.hpp"

namespace kinfu::test {
namespace {

// Pixels of the pyramid level the point scenes stand in for: 1 % of them is the minimum of 64
// inliers, which the scenes exceed.
constexpr std::int64_t kPixels = 6400;

double radians(double degrees) { return degrees * std::numbers::pi / 180.; }

// Index of A(i, j), i <= j, in the row-by-row upper triangle documented in icp_layout.h.
std::size_t upperTriangleIndex(int i, int j) { return static_cast<std::size_t>(6 * i - i * (i - 1) / 2 + (j - i)); }

TEST(IcpSystem, UnpacksTheSumLayout)
{
    IcpSums sums{};
    for (std::size_t k = 0; k < sums.size(); ++k)
        sums[k] = static_cast<double>(k);
    const IcpSystem system = IcpSystem::fromSums(sums);
    for (int i = 0; i < 6; ++i) {
        for (int j = i; j < 6; ++j) {
            EXPECT_EQ(system.A(i, j), static_cast<double>(upperTriangleIndex(i, j))) << i << ", " << j;
            EXPECT_EQ(system.A(j, i), system.A(i, j));
        }
        EXPECT_EQ(system.b(i), 21. + i);
    }
    EXPECT_EQ(system.squaredResidualSum, 27.);
    EXPECT_EQ(system.inliers, 28.);
    EXPECT_EQ(system.depthSum, 29.);
    EXPECT_EQ(system.validPoints, 30.);
}

TEST(IcpSolver, SolvesTheFullSystemWhenEveryDirectionIsConstrained)
{
    const IcpSystem system =
        exactSystem(planeAndSpheres(), motion({1., -2., 0.5}, 3., {0.02, -0.01, 0.03}), Eigen::Isometry3d::Identity());
    const IcpStep step = IcpSolver({}).solve(system, kPixels);
    ASSERT_EQ(step.status, TrackingStatus::Ok);
    EXPECT_EQ(step.constrainedDirections, 6);
    const Vector6d expected = system.A.ldlt().solve(system.b);
    EXPECT_LT((step.x - expected).norm(), 1e-12 * expected.norm());
    // The displacement of the step at the mean inlier depth L: |(L omega, tau)|
    Vector6d scaled = step.x;
    scaled.head<3>() *= system.depthSum / system.inliers;
    EXPECT_NEAR(step.displacement, scaled.norm(), 1e-12 * scaled.norm());
}

// The scaled eigenvalue ratio is a property of the scene's shape, not of its size: scaling all
// points by k scales the rotation block of A by k^2, the coupling by k and the mean depth by k.
TEST(IcpSolver, EigenvalueRatioDoesNotDependOnTheSceneScale)
{
    const IcpSolver solver({});
    const Eigen::Isometry3d truth = motion({1., 2., 3.}, 2., {0.01, -0.02, 0.015});
    std::vector<IcpStep> steps;
    std::vector<double> unscaledRatios;
    for (const double scale : {0.5, 1., 2.}) {
        PointScene scene = planeAndSpheres();
        for (SurfacePoint& p : scene)
            p.position *= scale;
        Eigen::Isometry3d scaledTruth = truth;
        scaledTruth.translation() *= scale;
        const IcpSystem system = exactSystem(scene, scaledTruth, Eigen::Isometry3d::Identity());
        steps.push_back(solver.solve(system, kPixels));
        ASSERT_EQ(steps.back().status, TrackingStatus::Ok);
        const Vector6d eigenvalues = Eigen::SelfAdjointEigenSolver<Matrix6d>(system.A).eigenvalues();
        unscaledRatios.push_back(eigenvalues(0) / eigenvalues(5));
    }
    for (std::size_t i = 1; i < steps.size(); ++i) {
        EXPECT_NEAR(steps[i].minEigenvalueRatio / steps[0].minEigenvalueRatio, 1., 1e-9);
        // The step itself: the rotation is scale-free, the translation scales.
        EXPECT_LT((steps[i].x.head<3>() - steps[0].x.head<3>()).norm(), 1e-12);
    }
    EXPECT_NEAR(steps[2].x.tail<3>().norm() / steps[0].x.tail<3>().norm(), 4., 1e-9);
    // Without the scaling, the ratio would change with the scale.
    EXPECT_GT(std::abs(unscaledRatios[2] / unscaledRatios[0] - 1.), 0.5);
}

// A system with a known eigen-decomposition; a mean depth of 1 m makes the scaling the identity.
TEST(IcpSolver, UpdatesOnlyWellConstrainedEigenDirections)
{
    Matrix6d seed;
    for (Eigen::Index i = 0; i < 36; ++i)
        seed(i) = std::sin(1.7 * static_cast<double>(i) + 0.3);
    const Matrix6d q = Eigen::HouseholderQR<Matrix6d>(seed).householderQ();
    Vector6d lambda;
    lambda << 1e-7, 5e-5, 0.02, 0.5, 1., 2.;
    Vector6d coefficients;
    coefficients << 1., 2., 3., 4., 5., 6.;

    IcpSystem system{};
    system.A = q * lambda.asDiagonal() * q.transpose();
    system.b = q * coefficients;
    system.inliers = system.depthSum = system.validPoints = 1000.;

    const IcpStep step = IcpSolver({}).solve(system, kPixels);
    ASSERT_EQ(step.status, TrackingStatus::Ok);
    // lambda_i > 1e-4 * lambda_max = 2e-4 holds for the last four.
    EXPECT_EQ(step.constrainedDirections, 4);
    EXPECT_NEAR(step.minEigenvalueRatio, 1e-7 / 2., 1e-15);
    Vector6d expected = Vector6d::Zero();
    for (Eigen::Index i = 2; i < 6; ++i)
        expected += coefficients(i) / lambda(i) * q.col(i);
    EXPECT_LT((step.x - expected).norm(), 1e-10 * expected.norm());
    EXPECT_NEAR(q.col(0).dot(step.x), 0., 1e-10);
    EXPECT_NEAR(q.col(1).dot(step.x), 0., 1e-10);
}

// Pins the degeneracy threshold from below: the in-plane degrees of freedom of a plane (x, y
// translation, rotation about its normal) are unobservable; model normals scattering by 0.5 deg
// per axis only make them look weakly constrained, with scaled eigenvalue ratios of about 1.6e-5
// for the rotation and 7.6e-5 and 8.0e-5 for the translations (sigma^2 = 7.6e-5, see
// IcpSolverSettings), 1.25 times below the threshold. They must stay frozen while the observable
// ones are corrected.
TEST(IcpSolver, FreezesTheInPlaneDegreesOfFreedomOfANoisyPlane)
{
    PointScene plane = planePoints(1.5, 0.9, 0.7, 60, 45);
    synthetic::NormalSampler noise(7);
    const double sigma = radians(0.5);
    for (SurfacePoint& p : plane) {
        // Two statements: the evaluation order of constructor arguments differs between compilers.
        const double x = sigma * noise();
        p.normal = Eigen::Vector3d(x, sigma * noise(), 1.).normalized();
    }

    // In-plane: 3 cm, -2 cm, 2 deg about z. Observable: 2 cm along z, tilts of 1 deg.
    Eigen::Isometry3d truth = Eigen::Isometry3d::Identity();
    truth.linear() = (Eigen::AngleAxisd(radians(2.), Eigen::Vector3d::UnitZ()) *
                      Eigen::AngleAxisd(radians(-1.), Eigen::Vector3d::UnitY()) *
                      Eigen::AngleAxisd(radians(1.), Eigen::Vector3d::UnitX()))
                         .toRotationMatrix();
    truth.translation() = Eigen::Vector3d(0.03, -0.02, 0.02);

    const IcpSolver solver({});
    Eigen::Isometry3d estimate = Eigen::Isometry3d::Identity();
    for (int iteration = 0; iteration < 5; ++iteration) {
        const IcpStep step = solver.solve(exactSystem(plane, truth, estimate), kPixels);
        ASSERT_EQ(step.status, TrackingStatus::Ok);
        EXPECT_EQ(step.constrainedDirections, 3);
        EXPECT_GT(step.minEigenvalueRatio, 1e-5);
        EXPECT_LT(step.minEigenvalueRatio, 3e-5);
        estimate = applyIncrement(step.x, estimate);
    }

    // Frozen: far from the true in-plane motion.
    EXPECT_LT(std::abs(estimate.translation().x()), 0.1 * 0.03);
    EXPECT_LT(std::abs(estimate.translation().y()), 0.1 * 0.02);
    const double yaw = std::atan2(estimate.linear()(1, 0), estimate.linear()(0, 0));
    EXPECT_LT(std::abs(yaw), 0.1 * radians(2.));
    // Corrected: the estimate maps the observed plane back onto the model plane z = 1.5.
    const Eigen::Isometry3d residualMotion = estimate * truth.inverse();
    const double tilt = std::acos(std::min(1., (residualMotion.linear() * Eigen::Vector3d::UnitZ()).z()));
    EXPECT_LT(tilt, radians(0.01));
    for (const Eigen::Vector3d& p : {Eigen::Vector3d(0., 0., 1.5), Eigen::Vector3d(0.5, -0.4, 1.5)})
        EXPECT_NEAR((residualMotion * p).z(), 1.5, 1e-4);
}

// Pins the degeneracy threshold from above: a weakly but validly constrained scene keeps all six
// directions and is solved exactly.
TEST(IcpSolver, KeepsAWeaklyConstrainedSceneFullyConstrained)
{
    const PointScene scene = weaklyConstrainedScene();
    const Eigen::Isometry3d truth = motion({0.3, -0.2, 1.}, 1.5, {0.01, -0.01, 0.02});
    const IcpSolver solver({});
    const IcpStep atTruth = solver.solve(exactSystem(scene, truth, truth), kPixels);
    EXPECT_GT(atTruth.minEigenvalueRatio, 1.1e-4);
    EXPECT_LT(atTruth.minEigenvalueRatio, 1.4e-4);
    Eigen::Isometry3d estimate = Eigen::Isometry3d::Identity();
    for (int iteration = 0; iteration < 5; ++iteration) {
        const IcpStep step = solver.solve(exactSystem(scene, truth, estimate), kPixels);
        ASSERT_EQ(step.status, TrackingStatus::Ok);
        EXPECT_EQ(step.constrainedDirections, 6);
        estimate = applyIncrement(step.x, estimate);
    }
    const PoseError error = poseError(estimate, truth);
    EXPECT_LT(error.translation, 1e-9);
    EXPECT_LT(error.rotationDeg, 1e-7);
}

TEST(IcpSolver, NeedsEnoughInliers)
{
    const IcpSolver solver({});
    IcpSystem system =
        exactSystem(planeAndSpheres(), motion({0., 1., 0.}, 1., {0.01, 0., 0.}), Eigen::Isometry3d::Identity());
    // At least max(64, 1 % of the level's pixels).
    for (const auto& [inliers, pixels, status] :
         {std::tuple{63., std::int64_t{1000}, TrackingStatus::NotEnoughCorrespondences},
          std::tuple{64., std::int64_t{1000}, TrackingStatus::Ok},
          std::tuple{3071., std::int64_t{640 * 480}, TrackingStatus::NotEnoughCorrespondences},
          std::tuple{3072., std::int64_t{640 * 480}, TrackingStatus::Ok}}) {
        system.inliers = inliers;
        const IcpStep step = solver.solve(system, pixels);
        EXPECT_EQ(step.status, status) << inliers << " inliers of " << pixels << " pixels";
        if (status != TrackingStatus::Ok) {
            EXPECT_EQ(step.x, Vector6d::Zero());
            EXPECT_EQ(step.displacement, 0.);
        }
    }
}

TEST(IcpSolver, ReportsNonFiniteSystemsAsDiverged)
{
    const IcpSolver solver({});
    const IcpSystem valid =
        exactSystem(planeAndSpheres(), motion({0., 1., 0.}, 1., {0.01, 0., 0.}), Eigen::Isometry3d::Identity());
    IcpSystem system = valid;
    system.A(2, 3) = system.A(3, 2) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(solver.solve(system, kPixels).status, TrackingStatus::Diverged);
    system = valid;
    system.b(4) = std::numeric_limits<double>::infinity();
    EXPECT_EQ(solver.solve(system, kPixels).status, TrackingStatus::Diverged);
    system = valid;
    system.depthSum = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ(solver.solve(system, kPixels).status, TrackingStatus::Diverged);
}

TEST(IcpSolver, RejectsImplausibleMotionsAndInlierRatios)
{
    const IcpSolver solver({});
    IcpSystem level0{};
    level0.validPoints = 1000.;
    level0.inliers = 100.;
    const Eigen::Vector3d axis(0.6, 0., 0.8);
    EXPECT_EQ(solver.checkPlausibility(motion(axis, 14.9, axis * 0.149), level0), TrackingStatus::Ok);
    EXPECT_EQ(solver.checkPlausibility(motion(axis, 0., axis * 0.151), level0), TrackingStatus::Implausible);
    EXPECT_EQ(solver.checkPlausibility(motion(axis, 15.1, Eigen::Vector3d::Zero()), level0),
              TrackingStatus::Implausible);
    level0.inliers = 99.;
    EXPECT_EQ(solver.checkPlausibility(Eigen::Isometry3d::Identity(), level0), TrackingStatus::Implausible);
}

TEST(TrackingStatus, IsNamedAsInTheCode)
{
    EXPECT_EQ(nameOf(TrackingStatus::Ok), "Ok");
    EXPECT_EQ(nameOf(TrackingStatus::NotEnoughCorrespondences), "NotEnoughCorrespondences");
    EXPECT_EQ(nameOf(TrackingStatus::Implausible), "Implausible");
    EXPECT_EQ(nameOf(TrackingStatus::Diverged), "Diverged");
}

// The update that ends a level was decided on fr1/xyz and fr1/desk (see IcpSettings::minUpdate). On
// the synthetic scenes of the tests the levels end almost as early with 1e-6 m, so no other test
// notices a change of it, which has to be measured on the real frame sets again.
TEST(IcpSettings, EndALevelAtTheUpdateDecidedOnRealData)
{
    EXPECT_EQ(IcpSettings{}.minUpdate, 1e-5);
}

} // namespace
} // namespace kinfu::test
