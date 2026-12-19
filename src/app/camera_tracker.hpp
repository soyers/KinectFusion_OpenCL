#pragma once

#include <optional>

#include <Eigen/Geometry>
#include <opencv2/core.hpp>

#include "kinfu/intrinsics.hpp"

#include "cpu_icp.hpp"
#include "tum_dataset.hpp"

namespace kinfu::app {

// The poses of the cameras of a sequence relative to the camera of its first frame, T_camera0_camera,
// tracked by the CPU ICP (see CpuIcp), which the application gives the pipeline as the poses of the
// frames.
class CameraTracker {
public:
    CameraTracker(const Intrinsics& intrinsics, float depthMax);

    // The pose of the camera of the next frame of the sequence, the identity for the first frame.
    // depth: the depth of frame in metres (see metricDepth). The CPU ICP aligns it with the model
    // predicted from the pose of the last tracked frame, modelColors (CV_32FC3) and modelDepth (CV_32FC1
    // [m]); it moves the pose of that frame by the motion it estimates. Empty if the ICP fails.
    [[nodiscard]] std::optional<Eigen::Isometry3d> track(const TumFrame& frame, const cv::Mat& depth,
                                                         const cv::Mat& modelColors, const cv::Mat& modelDepth);

private:
    CpuIcp icp_;
    Eigen::Isometry3d T_camera0_camera_ = Eigen::Isometry3d::Identity(); // of the last tracked frame
    bool hasTracked_ = false;
};

} // namespace kinfu::app
