#pragma once

#include <opencv2/core.hpp>

#include "kinfu/depth_range.hpp"

namespace kinfu::app {

// The depth image raw (CV_16UC1, 1 / depthScale m per unit) in metres, CV_32FC1 with NaN where the
// depth is not in depthRange: the depth that the library computes on the device (InputFrame), with
// the same arithmetic, for the parts of the application that work on the host
[[nodiscard]] cv::Mat metricDepth(const cv::Mat& raw, float depthScale, const DepthRange& depthRange);

} // namespace kinfu::app
