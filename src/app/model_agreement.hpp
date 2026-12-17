#pragma once

#include <opencv2/core.hpp>

namespace kinfu::app {

// How well the model, predicted from the pose of a frame, explains the depth measured in the frame
struct ModelAgreement {
    double coverage;         // share of the valid measured depths for which the model predicts a depth
    double meanAbsDepthDiff; // mean absolute difference between predicted and measured depth in metres
};

// measuredDepth and predictedDepth are CV_32FC1 images of the same size in metres, NaN where the
// measured depth is invalid (see metricDepth) or the model predicts no surface. Both values are 0 if
// nothing can be compared.
ModelAgreement modelAgreement(const cv::Mat& measuredDepth, const cv::Mat& predictedDepth);

} // namespace kinfu::app
