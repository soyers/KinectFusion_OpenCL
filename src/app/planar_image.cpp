#include "planar_image.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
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

void interleave(cv::Mat& dst, std::span<const float> src)
{
    requireContinuousFloatImage(dst, "interleave");
    float* pixels = reinterpret_cast<float*>(dst.data);
    const std::size_t pixelCount = dst.total();
    const std::size_t channels = static_cast<std::size_t>(dst.channels());
    if (src.size() != channels * pixelCount)
        throw std::invalid_argument("interleave: expected " + std::to_string(channels * pixelCount) +
                                    " values for the image, got " + std::to_string(src.size()));
    for (std::size_t c = 0; c < channels; ++c)
        for (std::size_t i = 0; i < pixelCount; ++i)
            pixels[channels * i + channels - 1 - c] = src[i + pixelCount * c];
}

ValueRange validRange(std::span<const float> values)
{
    ValueRange range{std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN()};
    for (const float value : values) {
        if (std::isnan(value))
            continue;
        range.max = std::isnan(range.max) ? value : std::max(range.max, value);
        range.min = std::isnan(range.min) ? value : std::min(range.min, value);
    }
    return range;
}

} // namespace kinfu::app
