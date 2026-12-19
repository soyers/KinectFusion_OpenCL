// Tests of the poses that the application gives the pipeline when the camera follows the ground truth.
// They need neither an OpenCL device nor images.
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <optional>
#include <stdexcept>

#include <gtest/gtest.h>

#include "ground_truth_poses.hpp"
#include "kinfu/pose.hpp"

namespace kinfu::app::test {
namespace {

Eigen::Isometry3d poseOf(const Eigen::Vector3d& translation, const Eigen::Vector3d& axis, double degrees)
{
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.linear() = Eigen::AngleAxisd(degrees * std::numbers::pi / 180., axis.normalized()).toRotationMatrix();
    pose.translation() = translation;
    return pose;
}

// The ground truth poses T_world_camera of four frames of a sequence, far from the origin of the
// motion capture
std::array<Eigen::Isometry3d, 4> groundTruth()
{
    return {poseOf({10., -5., 0.5}, {0.5, 1., -2.}, 20.), poseOf({10.01, -4.99, 0.52}, {0.5, 1., -2.}, 20.4),
            poseOf({10.03, -4.98, 0.55}, {0.4, 1.1, -1.9}, 21.), poseOf({10.04, -4.95, 0.57}, {0.5, 1., -2.}, 21.3)};
}

// The pose of the first camera in a volume, which the first frame that the pipeline fuses without a
// pose places. Its rotation is not the identity, so that the pose is not a fixed point of compose:
// the tests tell a pose that is kept as given from one that was composed with the identity.
Eigen::Isometry3d firstCameraInVolume()
{
    return poseOf({0.02, 0.05, -1.3}, {0.3, 0.2, 1.}, 7.);
}

double angleDegrees(const Eigen::Matrix3d& rotation)
{
    return std::fabs(Eigen::AngleAxisd(rotation).angle()) * 180. / std::numbers::pi;
}

// Whether two poses are the same up to rounding: 1e-12 m and 1e-9 degrees
void expectNear(const Eigen::Isometry3d& actual, const Eigen::Isometry3d& expected)
{
    EXPECT_LT((actual.translation() - expected.translation()).norm(), 1e-12) << actual.matrix();
    EXPECT_LT(angleDegrees(actual.linear() * expected.linear().transpose()), 1e-9) << actual.matrix();
}

} // namespace

TEST(GroundTruthPoses, GiveNoPoseUntilTheVolumeIsPlaced)
{
    const auto world = groundTruth();
    const GroundTruthPoses poses(world[0]);
    EXPECT_FALSE(poses.T_volume_camera(world[0]).has_value());
    EXPECT_FALSE(poses.T_volume_camera(world[1]).has_value());
}

TEST(GroundTruthPoses, FollowTheGroundTruthRelativeToTheFirstCamera)
{
    const auto world = groundTruth();
    GroundTruthPoses poses(world[0]);
    poses.placeVolume(0, world[0], firstCameraInVolume());

    for (std::size_t index = 1; index < world.size(); ++index) {
        const std::optional<Eigen::Isometry3d> pose = poses.T_volume_camera(world[index]);
        ASSERT_TRUE(pose.has_value()) << "frame " << index;
        expectNear(*pose, firstCameraInVolume() * world[0].inverse() * world[index]);
    }
}

// The pose of a frame is composed from the ground truth in double precision and re-orthonormalized,
// like every composed pose (see compose), and not rounded to float on the way
TEST(GroundTruthPoses, ComposeThePoseOfAFrameFromTheFirstCameraInTheVolume)
{
    const auto world = groundTruth();
    GroundTruthPoses poses(world[0]);
    poses.placeVolume(0, world[0], firstCameraInVolume());

    const std::optional<Eigen::Isometry3d> pose = poses.T_volume_camera(world[1]);
    ASSERT_TRUE(pose.has_value());
    EXPECT_EQ(pose->matrix(), compose(firstCameraInVolume(), compose(world[0].inverse(), world[1])).matrix());
}

// A frame with too few valid depths does not place the volume, so the first frame that the pipeline
// fuses without a pose can be a later one (see Pipeline::processFrame). The pipeline fuses it at the
// pose that places its camera, and the frames after it follow the motion of the ground truth from
// that camera.
TEST(GroundTruthPoses, FollowTheGroundTruthFromTheFrameThatPlacedTheVolume)
{
    const auto world = groundTruth();
    GroundTruthPoses poses(world[0]);
    EXPECT_FALSE(poses.T_volume_camera(world[0]).has_value());
    EXPECT_FALSE(poses.T_volume_camera(world[1]).has_value());

    const Eigen::Isometry3d placedPose = poseOf({-0.01, 0.04, -1.25}, {0., 0., 1.}, 0.);
    poses.placeVolume(2, world[2], placedPose);

    // The frame that placed the volume is at the pose that the pipeline gave it
    const std::optional<Eigen::Isometry3d> placed = poses.T_volume_camera(world[2]);
    ASSERT_TRUE(placed.has_value());
    expectNear(*placed, placedPose);

    const std::optional<Eigen::Isometry3d> next = poses.T_volume_camera(world[3]);
    ASSERT_TRUE(next.has_value());
    expectNear(*next, placedPose * world[2].inverse() * world[3]);
    // That is the motion of the ground truth between the two cameras
    expectNear(placedPose.inverse() * *next, world[2].inverse() * world[3]);
}

TEST(GroundTruthPoses, RefuseToPlaceTheVolumeTwice)
{
    const auto world = groundTruth();
    GroundTruthPoses poses(world[0]);
    poses.placeVolume(0, world[0], firstCameraInVolume());
    EXPECT_THROW(poses.placeVolume(1, world[1], firstCameraInVolume()), std::logic_error);
}

} // namespace kinfu::app::test
