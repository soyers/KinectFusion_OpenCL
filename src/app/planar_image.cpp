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

void layer(float* dst, const cv::Mat& src)
{
    requireContinuousFloatImage(src, "layer");
    const float* pixels = reinterpret_cast<const float*>(src.data);
    const std::size_t pixelCount = src.total();
    const std::size_t channels = static_cast<std::size_t>(src.channels());
    for (std::size_t c = 0; c < channels; ++c)
        for (std::size_t i = 0; i < pixelCount; ++i)
            dst[i + pixelCount * c] = pixels[channels * i + channels - 1 - c];
}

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

Eigen::Vector3f calculateCentroid(const float* vertexMap, std::size_t w, std::size_t h)
{
    double sum[3] = {0.0, 0.0, 0.0};
    std::size_t counter = 0;
    const std::size_t nPixels = w * h;
    for (std::size_t i = 0; i < nPixels; ++i) {
        const float vx = vertexMap[i];
        const float vy = vertexMap[i + nPixels];
        const float vz = vertexMap[i + nPixels * 2];
        if (!std::isnan(vx) && !std::isnan(vy) && !std::isnan(vz)) {
            sum[0] += vx;
            sum[1] += vy;
            sum[2] += vz;
            ++counter;
        }
    }
    if (counter == 0)
        return Eigen::Vector3f::Zero();
    return Eigen::Vector3f(static_cast<float>(sum[0] / counter), static_cast<float>(sum[1] / counter),
                           static_cast<float>(sum[2] / counter));
}

} // namespace kinfu::app
