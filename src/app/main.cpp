// kinect_fusion: reconstructs a sequence of the TUM RGB-D benchmark with the kinfu library. The camera
// follows the ground truth poses of the sequence or is tracked by the ICP of OpenCV. For every frame
// the program reports how well the model explains the measured depth, and the stage timings.
#include <algorithm>
#include <cstddef>
#include <exception>
#include <iomanip>
#include <iostream>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Geometry>
#include <opencv2/core.hpp>

#include "kinfu/gpu/buffer.hpp"
#include "kinfu/gpu/device.hpp"
#include "kinfu/gpu/stopwatch.hpp"
#include "kinfu/intrinsics.hpp"
#include "kinfu/pipeline.hpp"
#include "kinfu/pose.hpp"

#include "camera_tracker.hpp"
#include "depth_image.hpp"
#include "model_agreement.hpp"
#include "param_provider.hpp"
#include "planar_image.hpp"
#include "tum_dataset.hpp"
#include "tum_trajectory.hpp"
#include "viewer.hpp"
#include "volume_slices.hpp"

namespace kinfu::app {
namespace {

// The camera of the fr1 sequences of the TUM RGB-D benchmark, the only ones supported (see
// data/downloadFreiburg.py), for images of width x height pixels
Intrinsics fr1Camera(int width, int height)
{
    return {517.3f, 516.5f, 318.6f, 255.3f, width, height};
}

Settings settingsOf(paramProvider& parameters)
{
    Settings settings;
    settings.volume = {static_cast<int>(parameters.volumeRes()), parameters.volumeSize(), parameters.tsdfMaxTrunc(),
                       parameters.tsdfMinTrunc(), parameters.tsdfMaxWeight()};
    settings.depthMax = parameters.depthTruncation();
    settings.normalDerivativeTruncation = parameters.normalDerivTrunc();
    return settings;
}

// The device named by --opencl-device, otherwise by KINFU_OPENCL_DEVICE (see gpu::selectDevice)
gpu::Device openclDevice(const std::string& name)
{
    return gpu::Device({.name = name.empty() ? gpu::deviceNameFromEnvironment() : name});
}

// Identifies the device in the output, results and timings depend on it
void printDevice(const gpu::Device& device)
{
    std::cout << "OpenCL platform: " << device.platform().getInfo<CL_PLATFORM_NAME>() << '\n'
              << "OpenCL platform version: " << device.platform().getInfo<CL_PLATFORM_VERSION>() << '\n'
              << "OpenCL device: " << device.device().getInfo<CL_DEVICE_NAME>() << '\n'
              << "OpenCL device version: " << device.device().getInfo<CL_DEVICE_VERSION>() << '\n'
              << "OpenCL driver version: " << device.device().getInfo<CL_DRIVER_VERSION>() << std::endl;
}

// The model predicted from the pose of the last fused frame, on the host: the input of the CPU ICP and
// of the model agreement
struct HostModel {
    cv::Mat depth;  // CV_32FC1 [m], NaN where the model has no surface
    cv::Mat colors; // CV_32FC3, BGR in [0, 1]
};

HostModel download(const cl::CommandQueue& queue, const SurfaceMaps& model, const Intrinsics& intrinsics)
{
    HostModel host{cv::Mat(intrinsics.height, intrinsics.width, CV_32FC1),
                   cv::Mat(intrinsics.height, intrinsics.width, CV_32FC3)};
    gpu::download(queue, model.depth, std::span<float>(host.depth.ptr<float>(), host.depth.total()));
    interleave(host.colors, gpu::download<float>(queue, model.colors).data());
    return host;
}

// Prints how well the model predicted from the pose of a frame explains the depth measured in it, with
// 8 significant digits, so that comparisons of runs are not limited by the printed precision
void printModelAgreement(const cv::Mat& measuredDepth, const cv::Mat& predictedDepth, float depthMax)
{
    const ModelAgreement agreement = modelAgreement(measuredDepth, predictedDepth, depthMax);
    std::ostringstream line;
    line << std::setprecision(8) << "Model agreement: coverage=" << agreement.coverage
         << " mean_abs_depth_diff=" << agreement.meanAbsDepthDiff;
    std::cout << line.str() << std::endl;
}

int run(int argc, char* argv[])
try {
    paramProvider parameters(argc, argv);
    const TumDataset dataset(parameters.inputPath(), parameters.assocFilename());
    if (dataset.size() == 0)
        throw std::runtime_error("The association file does not contain any frames");
    const std::size_t frameCount =
        parameters.maxFrames() > 0 ? std::min<std::size_t>(parameters.maxFrames(), dataset.size()) : dataset.size();

    const gpu::Device device = openclDevice(parameters.openclDevice());
    printDevice(device);
    const cl::CommandQueue& queue = device.queue();

    // The first frame tells the image size, and its ground truth pose is the origin of the others
    const TumFrame firstFrame = dataset.frame(0);
    const Intrinsics intrinsics = fr1Camera(firstFrame.depth.cols, firstFrame.depth.rows);
    const Settings settings = settingsOf(parameters);
    Pipeline pipeline(device, intrinsics, settings);
    const Tracker trackerKind = parameters.isUseICP() ? Tracker::CpuIcp : Tracker::GroundTruth;
    CameraTracker tracker(trackerKind, intrinsics, settings.depthMax, firstFrame.T_world_camera);
    std::optional<Viewer> viewer;
    if (!parameters.isHeadless())
        viewer.emplace(intrinsics);

    // Estimated camera pose of every frame, identified by the timestamp of its depth image
    std::optional<TumTrajectoryWriter> trajectory;
    if (!parameters.trajectoryPath().empty())
        trajectory.emplace(parameters.trajectoryPath());

    gpu::Stopwatch frameTime(queue);
    gpu::Stopwatch trackingTime(queue);
    // The pose of the first camera in the volume, which the pipeline places on the first frame, and the
    // pose of the camera of the last fused frame
    Eigen::Isometry3d T_volume_camera0 = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d T_volume_camera = Eigen::Isometry3d::Identity();
    HostModel model;
    std::size_t trackingFailures = 0;
    for (std::size_t index = 0; index < frameCount; ++index) {
        frameTime.start();
        const TumFrame frame = dataset.frame(index);
        // Checked before the tracker sees the frame: the ICP of OpenCV would report another size as a
        // tracking failure
        if (frame.depth.cols != intrinsics.width || frame.depth.rows != intrinsics.height)
            throw std::runtime_error("Frame " + std::to_string(index) + " has " + std::to_string(frame.depth.cols) +
                                     " x " + std::to_string(frame.depth.rows) + " pixels, the first frame " +
                                     std::to_string(intrinsics.width) + " x " + std::to_string(intrinsics.height) +
                                     ": all frames of a sequence must have the same size");

        trackingTime.start();
        const cv::Mat depth = metricDepth(frame.depth, frame.depthScale, settings.depthMax);
        const std::optional<Eigen::Isometry3d> T_camera0_camera =
            tracker.track(frame, depth, model.colors, model.depth);
        const double trackingMilliseconds = trackingTime.elapsedMilliseconds();
        const bool tracked = T_camera0_camera.has_value();

        std::optional<FrameResult> result;
        if (tracked) {
            // The first frame places the volume, the others are fused at their pose
            result = index == 0 ? pipeline.processFrame(frame.view())
                                : pipeline.processFrame(frame.view(), compose(T_volume_camera0, *T_camera0_camera));
            if (index == 0)
                T_volume_camera0 = result->T_volume_camera;
            T_volume_camera = result->T_volume_camera;
            model = download(queue, pipeline.model(), intrinsics);
            printModelAgreement(depth, model.depth, settings.depthMax);
        } else {
            // Fusing the frame at a wrong pose would corrupt the model. The model predicted from the
            // previous pose stays valid for tracking the next frame.
            ++trackingFailures;
            std::cout << "Model agreement: skipped (tracking failed)" << std::endl;
        }
        if (trajectory)
            trajectory->write(frame.depthTimestamp, T_volume_camera);

        if (viewer)
            viewer->show(queue, pipeline, depth, model.depth);

        std::cout << "Frame: " << index << (tracked ? " integrated" : " not integrated (tracking failed)") << '\n'
                  << "Frame time: " << frameTime.elapsedMilliseconds() << "ms" << '\n';
        if (trackerKind == Tracker::CpuIcp)
            std::cout << "ICP time: " << trackingMilliseconds << "ms" << '\n';
        if (result)
            std::cout << "Surface measurement time: " << result->timings.surfaceMeasurement << "ms" << '\n'
                      << "TSDF integration time: " << result->timings.integration << "ms" << '\n'
                      << "Raycast time: " << result->timings.raycast << "ms" << '\n';
        std::cout << std::flush;
    }
    std::cout << "Tracking failures: " << trackingFailures << " of " << frameCount << " frames" << std::endl;

    if (trajectory)
        trajectory->close();
    if (!parameters.slicesDir().empty()) {
        const std::vector<float> values = gpu::download<float>(queue, pipeline.volume().values());
        const auto resolution = static_cast<std::size_t>(settings.volume.resolution);
        writeVolumeSlices(values.data(), resolution, resolution, resolution, parameters.slicesDir(), "TSDFValues");
    }
    return 0;
} catch (const helpCalled& help) {
    std::cout << help.what() << std::endl;
    return 0;
} catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << std::endl;
    return 1;
}

} // namespace
} // namespace kinfu::app

int main(int argc, char* argv[])
{
    return kinfu::app::run(argc, argv);
}
