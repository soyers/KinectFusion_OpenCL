#pragma once

#include <optional>

#include <Eigen/Geometry>
#include <opencv2/core.hpp>

#include "kinfu/intrinsics.hpp"

#include "cpu_icp.hpp"
#include "tum_dataset.hpp"

namespace kinfu::app {

// Where the poses of the cameras come from
enum class Tracker {
    GroundTruth, // the poses of the sequence
    CpuIcp       // the ICP of OpenCV, see CpuIcp
};

// The poses of the cameras of a sequence relative to the camera of its first frame, T_camera0_camera.
// The pipeline of the library does not track the camera yet, so the application does.
class CameraTracker {
public:
    // For a sequence whose first frame has the ground truth pose T_world_camera0
    CameraTracker(Tracker tracker, const Intrinsics& intrinsics, float depthMax,
                  const Eigen::Isometry3d& T_world_camera0);

    // The pose of the camera of the next frame of the sequence, the identity for the first frame.
    // depth: the depth of frame in metres (see metricDepth). The CPU ICP aligns it with the model
    // predicted from the pose of the last tracked frame, modelColors (CV_32FC3) and modelDepth (CV_32FC1
    // [m]); it moves the pose of that frame by the motion it estimates. Empty if the ICP fails.
    [[nodiscard]] std::optional<Eigen::Isometry3d> track(const TumFrame& frame, const cv::Mat& depth,
                                                         const cv::Mat& modelColors, const cv::Mat& modelDepth);

private:
    Tracker tracker_;
    CpuIcp icp_;
    Eigen::Isometry3d T_camera0_world_;
    Eigen::Isometry3d T_camera0_camera_ = Eigen::Isometry3d::Identity(); // of the last tracked frame
    bool hasTracked_ = false;
};

} // namespace kinfu::app
