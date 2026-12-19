// Tests of the tracking of the camera by the application, with the ICP of OpenCV on renderings of the
// analytic scene or with the ground truth. They do not need an OpenCL device.
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>

#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>

#include "camera_tracker.hpp"
#include "cpu_icp.hpp"
#include "synthetic_scene.hpp"

namespace kinfu::app::test {
namespace {

Intrinsics intrinsicsOf(const synthetic::Intrinsics& camera)
{
    return {camera.fx, camera.fy, camera.cx, camera.cy, camera.width, camera.height};
}

// A frame of a sequence with the rendering of the camera at T_world_camera; only the parts that the
// tracker reads
TumFrame frameOf(const synthetic::Rendering& rendering, const Eigen::Matrix4f& T_world_camera)
{
    TumFrame frame;
    rendering.color.convertTo(frame.bgr, CV_8U, 255.);
    frame.T_world_camera = Eigen::Isometry3d(T_world_camera.cast<double>());
    return frame;
}

double angleDegrees(const Eigen::Matrix3d& rotation)
{
    return std::fabs(Eigen::AngleAxisd(rotation).angle()) * 180. / std::numbers::pi;
}

} // namespace

TEST(CpuIcp, RecoversSmallCameraMotion)
{
    const synthetic::Scene scene = synthetic::defaultScene();
    const synthetic::Intrinsics camera = synthetic::Intrinsics::tum().scaled(2);
    const Eigen::Matrix4f previousPose = synthetic::trajectory(2)[0];
    const Eigen::Matrix4f motion = synthetic::makePose(1.f, -0.5f, Eigen::Vector3f(0.01f, -0.005f, 0.008f));

    const synthetic::Rendering previous = synthetic::render(scene, camera, previousPose);
    const synthetic::Rendering current = synthetic::render(scene, camera, previousPose * motion);
    cv::Mat currentGray;
    cv::cvtColor(current.color, currentGray, cv::COLOR_BGR2GRAY);

    const CpuIcp icp(intrinsicsOf(camera), 3.f);
    const std::optional<Eigen::Isometry3d> estimated =
        icp.estimateMotion(previous.color, previous.depth, currentGray, current.depth);
    ASSERT_TRUE(estimated.has_value());

    const Eigen::Isometry3d expected(motion.cast<double>());
    EXPECT_LT((estimated->translation() - expected.translation()).norm(), 0.002) << estimated->matrix();
    EXPECT_LT(angleDegrees(estimated->linear() * expected.linear().transpose()), 0.2) << estimated->matrix();
}

TEST(CpuIcp, FailsWithoutValidDepth)
{
    const synthetic::Intrinsics camera = synthetic::Intrinsics::tum().scaled(4);
    const synthetic::Rendering previous =
        synthetic::render(synthetic::defaultScene(), camera, synthetic::trajectory(2)[0]);
    const cv::Mat invalid(camera.height, camera.width, CV_32FC1, cv::Scalar(std::numeric_limits<float>::quiet_NaN()));
    const cv::Mat gray(camera.height, camera.width, CV_32FC1, cv::Scalar(0.f));

    const CpuIcp icp(intrinsicsOf(camera), 3.f);
    EXPECT_FALSE(icp.estimateMotion(previous.color, previous.depth, gray, invalid).has_value());
}

TEST(CameraTracker, FollowsTheGroundTruthRelativeToTheFirstCamera)
{
    const Eigen::Matrix4f pose0 = synthetic::makePose(10.f, -5.f, Eigen::Vector3f(0.5f, 1.f, -2.f));
    const Eigen::Matrix4f pose1 = synthetic::makePose(12.f, -4.f, Eigen::Vector3f(0.6f, 1.1f, -1.9f));
    const synthetic::Intrinsics camera = synthetic::Intrinsics::tum().scaled(8);
    const synthetic::Rendering rendering = synthetic::render(synthetic::defaultScene(), camera, pose0);
    const TumFrame first = frameOf(rendering, pose0);
    const TumFrame second = frameOf(rendering, pose1);

    CameraTracker tracker(PoseSource::GroundTruth, intrinsicsOf(camera), 3.f, first.T_world_camera);
    const std::optional<Eigen::Isometry3d> T_camera0_camera0 = tracker.track(first, rendering.depth, {}, {});
    ASSERT_TRUE(T_camera0_camera0.has_value());
    EXPECT_EQ(T_camera0_camera0->matrix(), Eigen::Matrix4d::Identity());

    const std::optional<Eigen::Isometry3d> T_camera0_camera1 = tracker.track(second, rendering.depth, {}, {});
    ASSERT_TRUE(T_camera0_camera1.has_value());
    const Eigen::Isometry3d expected = first.T_world_camera.inverse() * second.T_world_camera;
    EXPECT_LT((T_camera0_camera1->translation() - expected.translation()).norm(), 1e-12);
    EXPECT_LT(angleDegrees(T_camera0_camera1->linear() * expected.linear().transpose()), 1e-9);
}

// A frame that the ICP cannot align is not tracked; the next frame is aligned with the model of the last
// tracked one and moves its pose
TEST(CameraTracker, KeepsThePoseOfTheLastTrackedFrameWhenTheIcpFails)
{
    const synthetic::Scene scene = synthetic::defaultScene();
    const synthetic::Intrinsics camera = synthetic::Intrinsics::tum().scaled(2);
    const Eigen::Matrix4f pose0 = synthetic::trajectory(2)[0];
    const Eigen::Matrix4f motion = synthetic::makePose(1.f, -0.5f, Eigen::Vector3f(0.01f, -0.005f, 0.008f));
    const synthetic::Rendering model = synthetic::render(scene, camera, pose0);
    const synthetic::Rendering moved = synthetic::render(scene, camera, pose0 * motion);
    const cv::Mat invalid(camera.height, camera.width, CV_32FC1, cv::Scalar(std::numeric_limits<float>::quiet_NaN()));

    CameraTracker tracker(PoseSource::CpuIcp, intrinsicsOf(camera), 3.f, Eigen::Isometry3d::Identity());
    ASSERT_TRUE(tracker.track(frameOf(model, pose0), model.depth, {}, {}).has_value());
    EXPECT_FALSE(tracker.track(frameOf(moved, pose0), invalid, model.color, model.depth).has_value());

    const std::optional<Eigen::Isometry3d> T_camera0_camera =
        tracker.track(frameOf(moved, pose0), moved.depth, model.color, model.depth);
    ASSERT_TRUE(T_camera0_camera.has_value());
    const Eigen::Isometry3d expected(motion.cast<double>());
    EXPECT_LT((T_camera0_camera->translation() - expected.translation()).norm(), 0.002);
    EXPECT_LT(angleDegrees(T_camera0_camera->linear() * expected.linear().transpose()), 0.2);
}

} // namespace kinfu::app::test
