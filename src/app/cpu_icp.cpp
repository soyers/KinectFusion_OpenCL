#include "cpu_icp.hpp"

#include <iostream>

#include <Eigen/Core>
#include <opencv2/core/eigen.hpp>

namespace kinfu::app {

CpuIcp::CpuIcp(float depthTrunc, Eigen::Matrix3f k) : currentPos(Eigen::Matrix4f::Identity())
{
    eigen2cv(k, cameraMatrix);
    cvICP = cv::rgbd::ICPOdometry::create(cameraMatrix, cv::rgbd::Odometry::DEFAULT_MIN_DEPTH(), depthTrunc);
}


bool CpuIcp::calculateTransform(cv::Mat currColor, cv::Mat currDepth, cv::Mat nextColor, cv::Mat nextDepth)
{
    cv::Ptr<cv::rgbd::OdometryFrame> frame_prev = cv::makePtr<cv::rgbd::OdometryFrame>(),
                                     frame_curr = cv::makePtr<cv::rgbd::OdometryFrame>();

    frame_curr->image = nextColor;
    frame_curr->depth = nextDepth;
    frame_prev->image = currColor;
    frame_prev->depth = currDepth;

    // Rt maps points of the source (next) frame into the destination (previous) frame,
    // i.e. it is the pose of the next camera relative to the previous one.
    cv::Mat nextPos;
    bool success = false;
    try
    {
        success = cvICP->compute(frame_curr, frame_prev, nextPos);
    }
    catch (const cv::Exception& e)
    {
        std::cerr << "ICP failed: " << e.what() << std::endl;
        success = false;
    }

    if (success && nextPos.rows == 4 && nextPos.cols == 4)
    {
        Eigen::Matrix4d nextPosEigen;
        cv2eigen(nextPos, nextPosEigen);
        if (nextPosEigen.allFinite())
            currentPos = currentPos * nextPosEigen.cast<float>();
        else
            success = false;
    }
    else
    {
        success = false;
    }

    if (!success)
        std::cerr << "ICP did not converge, keeping the previous pose" << std::endl;

    frame_prev->release();
    frame_curr->release();
    return success;
}

Eigen::Matrix4f CpuIcp::getCurrPos()
{
    return currentPos;
}

CpuIcp::~CpuIcp()
{
}

} // namespace kinfu::app
