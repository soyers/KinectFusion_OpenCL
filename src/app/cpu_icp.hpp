#pragma once

#include <optional>

#include <Eigen/Geometry>
#include <opencv2/core.hpp>
#include <opencv2/rgbd.hpp>

#include "kinfu/intrinsics.hpp"

namespace kinfu::app {

// Estimates the motion of the camera between two depth images with the ICP odometry of OpenCV (rgbd
// module of opencv_contrib), on the CPU.
class CpuIcp {
public:
    // Depths beyond maxDepth [m] are not used
    CpuIcp(const Intrinsics& intrinsics, float maxDepth);

    // The pose of the current camera relative to the previous one, T_previous_current, or nothing if
    // the alignment fails. The depth images are CV_32FC1 in metres with NaN where invalid, the
    // previous one is usually the model predicted from the previous pose.
    [[nodiscard]] std::optional<Eigen::Isometry3d> estimateMotion(const cv::Mat& previousImage,
                                                                  const cv::Mat& previousDepth,
                                                                  const cv::Mat& currentImage,
                                                                  const cv::Mat& currentDepth) const;

private:
    cv::Ptr<cv::rgbd::ICPOdometry> odometry_;
};

} // namespace kinfu::app
