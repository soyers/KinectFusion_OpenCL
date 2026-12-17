#include "planar_image.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace kinfu::app {
namespace {

void requireContinuousFloatImage(const cv::Mat& image, const char* function)
{
    if (image.depth() != CV_32F || !image.isContinuous())
        throw std::invalid_argument(std::string(function) + ": expected a continuous CV_32F image");
}

} // namespace

void interleave(cv::Mat& dst, const float* src)
{
    requireContinuousFloatImage(dst, "interleave");
    float* pixels = reinterpret_cast<float*>(dst.data);
    const std::size_t pixelCount = dst.total();
    const std::size_t channels = static_cast<std::size_t>(dst.channels());
    for (std::size_t c = 0; c < channels; ++c)
        for (std::size_t i = 0; i < pixelCount; ++i)
            pixels[channels * i + channels - 1 - c] = src[i + pixelCount * c];
}

void calcMinMax(const float* data, std::size_t count, float& minVal, float& maxVal)
{
    maxVal = std::numeric_limits<float>::quiet_NaN();
    minVal = std::numeric_limits<float>::quiet_NaN();
    for (std::size_t i = 0; i < count; ++i) {
        if (std::isnan(data[i]))
            continue;
        maxVal = std::isnan(maxVal) ? data[i] : std::max(maxVal, data[i]);
        minVal = std::isnan(minVal) ? data[i] : std::min(minVal, data[i]);
    }
}

} // namespace kinfu::app
