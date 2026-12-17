#pragma once

#include <opencv2/core.hpp>

namespace kinfu::app {

// The rule of isValidDepth in the kernels (kernels/common.cl of the library): measured depths up to
// and including depthMax are valid, NaN and depths of 1 cm or less are not
[[nodiscard]] bool isValidDepth(float depth, float depthMax);

// The depth image raw (CV_16UC1, 1 / depthScale m per unit) in metres, CV_32FC1 with NaN where the
// depth is invalid: the depth that the library computes on the device (InputFrame), with the same
// arithmetic, for the parts of the application that work on the host
[[nodiscard]] cv::Mat metricDepth(const cv::Mat& raw, float depthScale, float depthMax);

} // namespace kinfu::app
