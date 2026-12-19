#include "camera_tracker.hpp"

#include <iostream>

#include <opencv2/imgproc.hpp>

#include "kinfu/pose.hpp"

namespace kinfu::app {

CameraTracker::CameraTracker(const Intrinsics& intrinsics, float depthMax) : icp_(intrinsics, depthMax)
{
}

std::optional<Eigen::Isometry3d> CameraTracker::track(const TumFrame& frame, const cv::Mat& depth,
                                                      const cv::Mat& modelColors, const cv::Mat& modelDepth)
{
    if (!hasTracked_) {
        hasTracked_ = true;
        return T_camera0_camera_;
    }
    cv::Mat gray;
    cv::cvtColor(frame.bgr, gray, cv::COLOR_BGR2GRAY);
    const std::optional<Eigen::Isometry3d> motion = icp_.estimateMotion(modelColors, modelDepth, gray, depth);
    if (!motion) {
        std::cerr << "ICP did not converge, keeping the previous pose" << std::endl;
        return std::nullopt;
    }
    T_camera0_camera_ = compose(T_camera0_camera_, *motion);
    return T_camera0_camera_;
}

} // namespace kinfu::app
