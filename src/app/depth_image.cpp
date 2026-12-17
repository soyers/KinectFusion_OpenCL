#include "depth_image.hpp"

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace kinfu::app {

bool isValidDepth(float depth, float depthMax)
{
    return depth > 0.01f && depth <= depthMax;
}

cv::Mat metricDepth(const cv::Mat& raw, float depthScale, float depthMax)
{
    if (raw.type() != CV_16UC1)
        throw std::invalid_argument("metricDepth: expected a CV_16UC1 depth image");
    const float metresPerUnit = 1.f / depthScale;
    cv::Mat depth(raw.size(), CV_32FC1);
    for (int v = 0; v < raw.rows; ++v) {
        for (int u = 0; u < raw.cols; ++u) {
            const float metres = static_cast<float>(raw.at<std::uint16_t>(v, u)) * metresPerUnit;
            depth.at<float>(v, u) = isValidDepth(metres, depthMax) ? metres : std::numeric_limits<float>::quiet_NaN();
        }
    }
    return depth;
}

} // namespace kinfu::app
