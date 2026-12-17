// Unit tests of the trajectory evaluation in tools/. They do not need an OpenCL device.
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "trajectory_evaluation.hpp"

using namespace trajectory_evaluation;

namespace {
const double kPi = 3.14159265358979323846;

Eigen::Isometry3d makePose(const Eigen::Vector3d& axis, double angleDeg, const Eigen::Vector3d& translation)
{
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.linear() = Eigen::AngleAxisd(angleDeg * kPi / 180.0, axis.normalized()).toRotationMatrix();
    pose.translation() = translation;
    return pose;
}

// Smooth motion with rotations about changing axes and translations in all directions
std::vector<StampedPose> handHeldTrajectory(int count, double frameTime)
{
    std::vector<StampedPose> trajectory;
    for (int k = 0; k < count; ++k) {
        const double s = 0.1 * k;
        trajectory.push_back({1000.0 + k * frameTime,
                              makePose(Eigen::Vector3d(std::sin(s), 1.0, 0.3), 5.0 * s,
                                       Eigen::Vector3d(0.3 * std::cos(s), 0.2 * std::sin(2.0 * s), 0.05 * s))});
    }
    return trajectory;
}

// The same poses in another world frame
std::vector<StampedPose> transformed(std::vector<StampedPose> trajectory, const Eigen::Isometry3d& worldChange)
{
    for (StampedPose& p : trajectory)
        p.pose = worldChange * p.pose;
    return trajectory;
}

std::vector<StampedPose> read(const std::string& content)
{
    std::istringstream in(content);
    return readTrajectory(in, "test");
}
} // namespace

// ------------------------------------------------------------------ reading

TEST(TrajectoryReader, ParsesTumFormatSkippingCommentsBlankLinesAndCRLF)
{
    // 90 degree rotation about z, quaternion given unnormalized (scaled by 2 * sqrt(2))
    const std::vector<StampedPose> t = read("# timestamp tx ty tz qx qy qz qw\r\n"
                                            "\r\n"
                                            "1305031102.160407 1 2 3 0 0 2 2\r\n"
                                            "  2.5 -1e-3 0 0 0 0 0 1  \n");
    ASSERT_EQ(t.size(), 2u);
    EXPECT_EQ(t[0].timestamp, 1305031102.160407);
    EXPECT_TRUE(t[0].pose.translation().isApprox(Eigen::Vector3d(1, 2, 3)));
    EXPECT_TRUE(
        t[0].pose.linear().isApprox(makePose(Eigen::Vector3d::UnitZ(), 90.0, Eigen::Vector3d::Zero()).linear()));
    EXPECT_EQ(t[1].timestamp, 2.5);
    EXPECT_EQ(t[1].pose.translation().x(), -1e-3);
    EXPECT_TRUE(t[1].pose.linear().isIdentity());
}

TEST(TrajectoryReader, RejectsMalformedLines)
{
    for (const std::string line : {"1 2 3 4 5 6 7",          // missing value
                                   "1 2 3 4 5 6 7 8 9",      // extra value
                                   "1 2 3 x 5 6 7 8",        // not a number
                                   "1 2 3 4 0 0 0 0"})       // zero quaternion
    {
        SCOPED_TRACE(line);
        try {
            read("0 0 0 0 0 0 0 1\n" + line + "\n");
            ADD_FAILURE() << "no exception";
        } catch (const std::runtime_error& e) {
            EXPECT_EQ(std::string(e.what()).rfind("test:2: ", 0), 0u) << e.what();
        }
    }
    EXPECT_THROW(readTrajectory("/nonexistent/trajectory.txt"), std::runtime_error);
}

// ------------------------------------------------------------------ association

TEST(Association, AcceptsSmallestDifferencesFirstAndUsesEveryPoseOnce)
{
    std::vector<StampedPose> groundTruth = read("1.005 0 0 0 0 0 0 1\n"
                                                "1.020 0 0 0 0 0 0 1\n"
                                                "3.025 0 0 0 0 0 0 1\n");
    std::vector<StampedPose> estimate = read("1.003 0 0 0 0 0 0 1\n"
                                             "1.006 0 0 0 0 0 0 1\n"
                                             "3.000 0 0 0 0 0 0 1\n");

    // 1.006 takes 1.005 (difference 0.001), so 1.003 gets 1.020; 3.000 has no partner within 0.02 s
    const std::vector<Association> a = associate(groundTruth, estimate, 0.02);
    ASSERT_EQ(a.size(), 2u);
    EXPECT_EQ(a[0].estimate, 0u);
    EXPECT_EQ(a[0].groundTruth, 1u);
    EXPECT_EQ(a[1].estimate, 1u);
    EXPECT_EQ(a[1].groundTruth, 0u);

    EXPECT_EQ(associate(groundTruth, estimate, 0.03).size(), 3u);
}

// ------------------------------------------------------------------ errors

TEST(ErrorStatistics, OfKnownValues)
{
    std::vector<double> errors;
    for (int k = 100; k >= 1; --k)
        errors.push_back(k);
    const ErrorStatistics s = errorStatistics(errors);
    EXPECT_DOUBLE_EQ(s.rmse, std::sqrt(338350.0 / 100.0));   // sum of k^2 for k = 1..100
    EXPECT_DOUBLE_EQ(s.mean, 50.5);
    EXPECT_DOUBLE_EQ(s.median, 50.5);
    EXPECT_DOUBLE_EQ(s.p99, 99.0);
    EXPECT_DOUBLE_EQ(s.max, 100.0);

    errors.push_back(101.0);
    EXPECT_DOUBLE_EQ(errorStatistics(errors).median, 51.0);
    EXPECT_DOUBLE_EQ(errorStatistics(errors).p99, 100.0);   // rank ceil(0.99 * 101) = 100
    EXPECT_DOUBLE_EQ(errorStatistics({0.25}).p99, 0.25);

    const ErrorStatistics none = errorStatistics({});
    for (const double value : {none.rmse, none.mean, none.median, none.p99, none.max})
        EXPECT_TRUE(std::isnan(value));
}

TEST(TrajectoryErrors, RotationAngleInDegrees)
{
    EXPECT_NEAR(rotationAngleDegrees(Eigen::Matrix3d::Identity()), 0.0, 1e-12);
    EXPECT_NEAR(rotationAngleDegrees(makePose(Eigen::Vector3d(1, 2, -1), -30.0, Eigen::Vector3d::Zero()).linear()),
                30.0, 1e-9);
    EXPECT_NEAR(rotationAngleDegrees(makePose(Eigen::Vector3d(0, 1, 1), 180.0, Eigen::Vector3d::Zero()).linear()),
                180.0, 1e-9);
}

TEST(TrajectoryErrors, EstimateInAnotherWorldFrameHasNoError)
{
    const std::vector<StampedPose> groundTruth = handHeldTrajectory(60, 0.05);
    std::vector<StampedPose> estimate =
        transformed(groundTruth, makePose(Eigen::Vector3d(1, -2, 0.5), 30.0, Eigen::Vector3d(1, -2, 0.5)));
    for (StampedPose& p : estimate)
        p.timestamp += 0.004;
    const std::vector<Association> a = associate(groundTruth, estimate, 0.02);
    ASSERT_EQ(a.size(), 60u);

    const ErrorStatistics ate = absoluteTrajectoryError(groundTruth, estimate, a);
    EXPECT_LT(ate.max, 1e-9);
    EXPECT_LT(ate.rmse, 1e-9);

    for (const RelativePoseError& rpe : {relativePoseErrorPerFrame(groundTruth, estimate, a),
                                         relativePoseErrorPerInterval(groundTruth, estimate, a, 1.0)}) {
        EXPECT_GT(rpe.pairs, 0u);
        EXPECT_LT(rpe.translation.max, 1e-9);
        EXPECT_LT(rpe.rotation.max, 1e-6);
    }
}

TEST(TrajectoryErrors, KnownPositionNoiseGivesKnownAte)
{
    // Positions on a circle in the xy plane. The noise is along z with zero mean and equal for
    // opposite points, so it is uncorrelated with the positions and the optimal alignment of the
    // noisy estimate stays the identity (up to the change of the world frame).
    const double a = 0.01, b = 0.02;
    const double noise[8] = {a, -a, b, -b, a, -a, b, -b};
    std::vector<StampedPose> groundTruth, estimate;
    for (int k = 0; k < 8; ++k) {
        const double angle = 2.0 * kPi * k / 8;
        const Eigen::Isometry3d pose =
            makePose(Eigen::Vector3d::UnitZ(), 10.0 * k, Eigen::Vector3d(std::cos(angle), std::sin(angle), 0.0));
        Eigen::Isometry3d noisy = pose;
        noisy.translation().z() += noise[k];
        groundTruth.push_back({k * 0.1, pose});
        estimate.push_back({k * 0.1, noisy});
    }
    estimate = transformed(estimate, makePose(Eigen::Vector3d(0.2, 1, 0), 40.0, Eigen::Vector3d(3, 0, -1)));

    const ErrorStatistics ate = absoluteTrajectoryError(groundTruth, estimate, associate(groundTruth, estimate, 0.02));
    EXPECT_NEAR(ate.rmse, std::sqrt((a * a + b * b) / 2.0), 1e-12);
    EXPECT_NEAR(ate.mean, (a + b) / 2.0, 1e-12);
    EXPECT_NEAR(ate.median, (a + b) / 2.0, 1e-12);
    EXPECT_NEAR(ate.max, b, 1e-12);
}

TEST(TrajectoryErrors, ConstantDriftPerFrameGivesKnownRpe)
{
    // Every estimated motion between consecutive frames is off by the same small motion
    const Eigen::Isometry3d drift = makePose(Eigen::Vector3d(1, 1, 0), 0.5, Eigen::Vector3d(0.003, 0.0, -0.004));
    const std::vector<StampedPose> groundTruth = handHeldTrajectory(40, 0.05);
    std::vector<StampedPose> estimate = {groundTruth[0]};
    for (size_t k = 1; k < groundTruth.size(); ++k) {
        const Eigen::Isometry3d trueMotion = groundTruth[k - 1].pose.inverse() * groundTruth[k].pose;
        estimate.push_back({groundTruth[k].timestamp, estimate.back().pose * trueMotion * drift});
    }

    const RelativePoseError rpe =
        relativePoseErrorPerFrame(groundTruth, estimate, associate(groundTruth, estimate, 0.02));
    EXPECT_EQ(rpe.pairs, 39u);
    for (const double translation : {rpe.translation.rmse, rpe.translation.p99, rpe.translation.max})
        EXPECT_NEAR(translation, 0.005, 1e-12);
    for (const double rotation : {rpe.rotation.rmse, rpe.rotation.p99, rpe.rotation.max})
        EXPECT_NEAR(rotation, 0.5, 1e-9);
}

TEST(TrajectoryErrors, DriftAccumulatesOverTheInterval)
{
    // Screw motions about the z axis commute, so the drift of n frames is n times the drift of
    // one frame. 32 frames per second with exactly representable timestamps.
    const auto screw = [](double angleDeg, double translation) {
        return makePose(Eigen::Vector3d::UnitZ(), angleDeg, Eigen::Vector3d(0.0, 0.0, translation));
    };
    std::vector<StampedPose> groundTruth, estimate;
    for (int k = 0; k < 80; ++k) {
        groundTruth.push_back({k / 32.0, screw(2.0 * k, 0.01 * k)});
        estimate.push_back({k / 32.0, screw((2.0 + 0.1) * k, (0.01 + 0.001) * k)});
    }
    estimate = transformed(estimate, makePose(Eigen::Vector3d(1, 0, 0), 25.0, Eigen::Vector3d(0.5, 0.5, 0.5)));
    const std::vector<Association> a = associate(groundTruth, estimate, 0.02);

    const RelativePoseError perFrame = relativePoseErrorPerFrame(groundTruth, estimate, a);
    EXPECT_EQ(perFrame.pairs, 79u);
    EXPECT_NEAR(perFrame.translation.rmse, 0.001, 1e-12);
    EXPECT_NEAR(perFrame.rotation.rmse, 0.1, 1e-9);

    const RelativePoseError perSecond = relativePoseErrorPerInterval(groundTruth, estimate, a, 1.0);
    EXPECT_EQ(perSecond.pairs, 80u - 32u);
    EXPECT_NEAR(perSecond.translation.rmse, 32 * 0.001, 1e-12);
    EXPECT_NEAR(perSecond.rotation.rmse, 32 * 0.1, 1e-9);
}

TEST(TrajectoryErrors, TooShortTrajectories)
{
    const std::vector<StampedPose> groundTruth = handHeldTrajectory(10, 0.05);
    const std::vector<StampedPose> estimate(groundTruth.begin(), groundTruth.begin() + 2);
    const std::vector<Association> a = associate(groundTruth, estimate, 0.02);
    EXPECT_THROW(absoluteTrajectoryError(groundTruth, estimate, a), std::invalid_argument);

    // 10 frames cover less than one second
    const RelativePoseError rpe =
        relativePoseErrorPerInterval(groundTruth, groundTruth, associate(groundTruth, groundTruth, 0.02), 1.0);
    EXPECT_EQ(rpe.pairs, 0u);
    EXPECT_TRUE(std::isnan(rpe.translation.rmse));
    EXPECT_TRUE(std::isnan(rpe.rotation.rmse));
}
