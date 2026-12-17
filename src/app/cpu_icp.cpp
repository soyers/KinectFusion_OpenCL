#include "cpu_icp.hpp"

#include <iostream>

#include <opencv2/core/eigen.hpp>

namespace kinfu::app {

CpuIcp::CpuIcp(const Intrinsics& intrinsics, float maxDepth)
    : odometry_(cv::rgbd::ICPOdometry::create(
          cv::Mat(cv::Matx33f(intrinsics.fx, 0.f, intrinsics.cx, 0.f, intrinsics.fy, intrinsics.cy, 0.f, 0.f, 1.f)),
          cv::rgbd::Odometry::DEFAULT_MIN_DEPTH(), maxDepth))
{
}

std::optional<Eigen::Isometry3d> CpuIcp::estimateMotion(const cv::Mat& previousImage, const cv::Mat& previousDepth,
                                                        const cv::Mat& currentImage,
                                                        const cv::Mat& currentDepth) const
{
    // compute() stores the pyramids of the images in the frames
    auto previous = cv::makePtr<cv::rgbd::OdometryFrame>(previousImage, previousDepth);
    auto current = cv::makePtr<cv::rgbd::OdometryFrame>(currentImage, currentDepth);
    // Rt maps points of the source (current) frame into the destination (previous) frame
    cv::Mat Rt;
    try {
        if (!odometry_->compute(current, previous, Rt))
            return std::nullopt;
    } catch (const cv::Exception& error) {
        // Input that the ICP cannot align fails the tracking of the frame, not the program
        std::cerr << "ICP failed: " << error.what() << std::endl;
        return std::nullopt;
    }

    Eigen::Matrix4d motion;
    cv::cv2eigen(Rt, motion);
    if (!motion.allFinite())
        return std::nullopt;
    return Eigen::Isometry3d(motion);
}

} // namespace kinfu::app
