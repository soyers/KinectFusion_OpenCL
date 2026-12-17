#pragma once

#include <cstddef>

#include <Eigen/Core>
#include <opencv2/core.hpp>

namespace kinfu::app {

// The buffers of the kernels store an image as planes, one channel after the other, colors in RGB
// order. OpenCV stores the channels of a pixel next to each other, colors in BGR order.

// Copies the continuous CV_32F image src into the planes dst, which hold src.total() *
// src.channels() values. Throws std::invalid_argument for other images.
void layer(float* dst, const cv::Mat& src);

// Inverse of layer(): copies the planes src into the continuous CV_32F image dst
void interleave(cv::Mat& dst, const float* src);

// Smallest and largest of the count values in data that are not NaN, both NaN if there is none
void calcMinMax(const float* data, std::size_t count, float& minVal, float& maxVal);

// Centroid of the valid (not NaN) vertices of a w x h vertex map in planes, the origin if no vertex
// is valid
Eigen::Vector3f calculateCentroid(const float* vertexMap, std::size_t w, std::size_t h);

} // namespace kinfu::app
