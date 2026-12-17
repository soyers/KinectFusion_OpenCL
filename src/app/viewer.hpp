#pragma once

#include <cstddef>
#include <string>

#include <opencv2/core.hpp>

namespace kinfu::app {

// Shows image in the window winname at the screen position (x, y)
void displayImage(const cv::Mat& image, const std::string& winname, int x, int y);

// Shows a w x h image of 3 planes (see planar_image.hpp), e.g. a normal map, with its valid range
// scaled to [0, 1]
void show3DData(const float* data, std::size_t w, std::size_t h, const std::string& winname, int x, int y);

// Lets the windows draw their images and waits up to milliseconds for a key press
void updateWindows(int milliseconds);

} // namespace kinfu::app
