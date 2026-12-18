#pragma once

#include <span>

#include <opencv2/core.hpp>

namespace kinfu::app {

// The buffers of the kernels store an image as planes, one channel after the other, colors in RGB
// order. OpenCV stores the channels of a pixel next to each other, colors in BGR order.

// Copies the planes src into the continuous CV_32F image dst, reversing the order of the channels.
// Throws std::invalid_argument for other images and unless src has dst.total() * dst.channels()
// values.
void interleave(cv::Mat& dst, std::span<const float> src);

// The smallest and the largest of values
struct ValueRange {
    float min;
    float max;
};

// The range of the values that are not NaN, both NaN if there is none
[[nodiscard]] ValueRange validRange(std::span<const float> values);

} // namespace kinfu::app
