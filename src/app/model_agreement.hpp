#pragma once

#include <opencv2/core.hpp>

namespace kinfu::app {

// How well the model, predicted from the pose of a frame, explains the depth measured in the frame
struct ModelAgreement {
    double coverage;         // share of the valid measured depths for which the model predicts a depth
    double meanAbsDepthDiff; // mean absolute difference between predicted and measured depth in metres
};

// measuredDepth and predictedDepth are CV_32FC1 images of the same size in metres. predictedDepth
// is NaN where the model predicts no surface. Both values are 0 if nothing can be compared.
ModelAgreement modelAgreement(const cv::Mat& measuredDepth, const cv::Mat& predictedDepth, float depthTruncation);

// The rule of isValidDepth in the kernels (kernels/common.cl of the library): measured depths up
// to and including depthTrunc are valid, NaN and depths of 1 cm or less are not
bool isValidDepth(float v, float depthTrunc);

} // namespace kinfu::app
