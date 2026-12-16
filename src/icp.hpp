#ifndef ICP_HPP
#define ICP_HPP

#ifdef __APPLE__
    #include "OpenCL/opencl.h"
#else
    #include "CL/cl.h"
#endif

#include <Eigen/Dense>

#include <cmath>
#include <opencv2/core/eigen.hpp>
#include <opencv2/rgbd.hpp>

#include "helpers.hpp"

class icp
{
    private:
        cv::Mat cameraMatrix;
        cv::Ptr<cv::rgbd::ICPOdometry> cvICP;
        Eigen::Matrix4f currentPos;
    public:
        icp(cl_float depthTrunc, Eigen::Matrix3f k);
        // Estimates the motion from the previous frame (model prediction) to the next frame and
        // accumulates it into the current pose. Depth maps are CV_32FC1 in meters with NaN for
        // invalid pixels. Returns false and keeps the pose unchanged if the alignment fails.
        bool calculateTransform(cv::Mat currColor, cv::Mat currDepth, cv::Mat nextColor, cv::Mat nextDepth);
        Eigen::Matrix4f getCurrPos();
        ~icp();
};

#endif
