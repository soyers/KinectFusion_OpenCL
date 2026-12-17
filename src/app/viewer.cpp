#include "viewer.hpp"

#include <cmath>
#include <string>
#include <vector>

#include <opencv2/highgui.hpp>

#include "kinfu/gpu/buffer.hpp"
#include "planar_image.hpp"

namespace kinfu::app {
namespace {

// The Kinect delivers 30 frames per second
constexpr int kFramePeriodMilliseconds = 33;

// Position of the top left window on the screen
constexpr int kLeft = 100;
constexpr int kTop = 50;

void displayImage(const cv::Mat& image, const std::string& winname, int x, int y)
{
    cv::namedWindow(winname, cv::WINDOW_AUTOSIZE);
    cv::moveWindow(winname, x, y);
    cv::imshow(winname, image);
}

// Shows an image of 3 planes (see planar_image.hpp) on the device, e.g. a normal map, with its valid
// range scaled to [0, 1]
void show3DData(const cl::CommandQueue& queue, const cl::Buffer& planes, const Intrinsics& intrinsics,
                const std::string& winname, int x, int y)
{
    const std::vector<float> data = gpu::download<float>(queue, planes);
    float maxValue;
    float minValue;
    calcMinMax(data.data(), data.size(), minValue, maxValue);
    cv::Mat image(intrinsics.height, intrinsics.width, CV_32FC3);
    interleave(image, data.data());
    // Avoid division by zero for constant or completely invalid images
    if (std::isnan(minValue) || !(maxValue > minValue))
        image = cv::Scalar::all(0);
    else
        image = (image - minValue) / (maxValue - minValue);
    displayImage(image, winname, x, y);
}

} // namespace

Viewer::Viewer(const Intrinsics& intrinsics) : intrinsics_(intrinsics)
{
}

void Viewer::show(const cl::CommandQueue& queue, const Pipeline& pipeline, const cv::Mat& measuredDepth,
                  const cv::Mat& predictedDepth) const
{
    const int w = intrinsics_.width;
    const int h = intrinsics_.height;
    show3DData(queue, pipeline.measurement().normals, intrinsics_, "Normals", kLeft, kTop);
    show3DData(queue, pipeline.model().normals, intrinsics_, "RaycastNormals", kLeft, kTop + h);
    show3DData(queue, pipeline.model().colors, intrinsics_, "Raycast Colors", kLeft + w, kTop);
    show3DData(queue, pipeline.model().vertices, intrinsics_, "Raycast Vertices", kLeft + 2 * w, kTop);
    displayImage(predictedDepth, "Raycast Depth", kLeft + w, kTop + h);
    displayImage(measuredDepth, "Depth", kLeft + 2 * w, kTop + h);
    cv::waitKey(kFramePeriodMilliseconds);
}

} // namespace kinfu::app
