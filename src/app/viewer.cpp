#include "viewer.hpp"

#include <cmath>

#include <opencv2/highgui.hpp>

#include "planar_image.hpp"

namespace kinfu::app {

void displayImage(const cv::Mat& image, const std::string& winname, int x, int y)
{
    cv::namedWindow(winname, cv::WINDOW_AUTOSIZE);
    cv::moveWindow(winname, x, y);
    cv::imshow(winname, image);
}

void show3DData(const float* data, std::size_t w, std::size_t h, const std::string& winname, int x, int y)
{
    float maxValue;
    float minValue;
    calcMinMax(data, w * h * 3, minValue, maxValue);
    cv::Mat mData(static_cast<int>(h), static_cast<int>(w), CV_32FC3);
    interleave(mData, data);
    // Avoid division by zero for constant or completely invalid images
    if (std::isnan(minValue) || !(maxValue > minValue))
        mData = cv::Scalar::all(0);
    else
        mData = (mData - minValue) / (maxValue - minValue);
    displayImage(mData, winname, x, y);
}

void updateWindows(int milliseconds)
{
    cv::waitKey(milliseconds);
}

} // namespace kinfu::app
