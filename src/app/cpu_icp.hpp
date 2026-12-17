#pragma once

#include <Eigen/Core>
#include <opencv2/core.hpp>
#include <opencv2/rgbd.hpp>

namespace kinfu::app {

// Tracks the camera with the ICP odometry of OpenCV (rgbd module of opencv_contrib)
class CpuIcp
{
    private:
        cv::Mat cameraMatrix;
        cv::Ptr<cv::rgbd::ICPOdometry> cvICP;
        Eigen::Matrix4f currentPos;
    public:
        CpuIcp(float depthTrunc, Eigen::Matrix3f k);
        // Estimates the motion from the previous frame (model prediction) to the next frame and
        // accumulates it into the current pose. Depth maps are CV_32FC1 in meters with NaN for
        // invalid pixels. Returns false and keeps the pose unchanged if the alignment fails.
        bool calculateTransform(cv::Mat currColor, cv::Mat currDepth, cv::Mat nextColor, cv::Mat nextDepth);
        Eigen::Matrix4f getCurrPos();
        ~CpuIcp();
};

} // namespace kinfu::app
