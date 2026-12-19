// kinect_fusion: reconstructs a sequence of the TUM RGB-D benchmark with the kinfu library. The camera
// follows the ground truth poses of the sequence or is tracked by the ICP of the pipeline or by the ICP
// of OpenCV. For every frame the program reports how well the model explains the measured depth, the
// tracking and the stage timings.
#include <algorithm>
#include <cstddef>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <variant>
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
#include "ground_truth_poses.hpp"
#include "model_agreement.hpp"
#include "options.hpp"
#include "planar_image.hpp"
#include "tum_dataset.hpp"
#include "tum_trajectory.hpp"
#include "viewer.hpp"
#include "volume_slices.hpp"

namespace kinfu::app {
namespace {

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

// The model predicted from the pose of the last fused frame, on the host: the input of the model
// agreement and, with its colors, of the CPU ICP
struct HostModel {
    cv::Mat depth;  // CV_32FC1 [m], NaN where the model has no surface
    cv::Mat colors; // CV_32FC3, BGR in [0, 1]; empty unless the CPU ICP reads them
};

// The model before the first fused frame, without a surface
HostModel emptyModel(const Intrinsics& intrinsics, bool withColors)
{
    return {cv::Mat(intrinsics.height, intrinsics.width, CV_32FC1,
                    cv::Scalar(std::numeric_limits<float>::quiet_NaN())),
            withColors ? cv::Mat(intrinsics.height, intrinsics.width, CV_32FC3, cv::Scalar::all(0.)) : cv::Mat()};
}

HostModel download(const cl::CommandQueue& queue, const SurfaceMaps& model, const Intrinsics& intrinsics,
                   bool withColors)
{
    HostModel host{cv::Mat(intrinsics.height, intrinsics.width, CV_32FC1), cv::Mat()};
    gpu::download(queue, model.depth, std::span<float>(host.depth.ptr<float>(), host.depth.total()));
    if (withColors) {
        host.colors = cv::Mat(intrinsics.height, intrinsics.width, CV_32FC3);
        interleave(host.colors, gpu::download<float>(queue, model.colors));
    }
    return host;
}

// Prints how well the model predicted from the pose of a frame explains the depth measured in it, with
// 8 significant digits, so that comparisons of runs are not limited by the printed precision
void printModelAgreement(const cv::Mat& measuredDepth, const cv::Mat& predictedDepth)
{
    const ModelAgreement agreement = modelAgreement(measuredDepth, predictedDepth);
    std::ostringstream line;
    line << std::setprecision(8) << "Model agreement: coverage=" << agreement.coverage
         << " mean_abs_depth_diff=" << agreement.meanAbsDepthDiff;
    std::cout << line.str() << std::endl;
}

// Prints the outcome of the tracking of a frame by the pipeline, with 8 significant digits
void printTracking(TrackingStatus status, const IcpStatistics& statistics)
{
    std::ostringstream line;
    line << std::setprecision(8) << "ICP: status=" << nameOf(status);
    for (std::size_t level = 0; level < statistics.iterations.size(); ++level)
        line << " iterations_l" << level << '=' << statistics.iterations[level];
    line << " inliers=" << statistics.inliers << " valid_points=" << statistics.validPoints
         << " rmse=" << statistics.rmse
         << " min_eigenvalue_ratio=" << statistics.minEigenvalueRatio
         << " constrained_directions=" << statistics.constrainedDirections << " converged=" << statistics.converged;
    std::cout << line.str() << '\n';
}

int run(int argc, char* argv[])
try {
    const std::variant<Options, HelpRequest> commandLine = parseCommandLine(argc, argv);
    if (const auto* help = std::get_if<HelpRequest>(&commandLine)) {
        std::cout << help->text << std::endl;
        return 0;
    }
    const Options& options = std::get<Options>(commandLine);
    std::cout << "Options:\n"
              << describe(options) << std::flush;

    const TumDataset dataset(options.input, options.associationFile, options.camera.depthScale);
    if (dataset.size() == 0)
        throw std::runtime_error("The association file does not contain any frames");
    const std::size_t frameCount =
        options.maxFrames > 0 ? std::min(options.maxFrames, dataset.size()) : dataset.size();

    const gpu::Device device = openclDevice(options.openclDevice);
    printDevice(device);
    const cl::CommandQueue& queue = device.queue();

    // The first frame tells the image size, and its ground truth pose is the origin of the others
    const TumFrame firstFrame = dataset.frame(0);
    const Intrinsics intrinsics = options.camera.intrinsics(firstFrame.depth.cols, firstFrame.depth.rows);
    const Settings& settings = options.settings;
    Pipeline pipeline(device, intrinsics, settings);
    // The poses of the trackers outside the pipeline
    std::optional<GroundTruthPoses> groundTruth;
    std::optional<CameraTracker> cameraTracker;
    if (options.tracker == Tracker::GroundTruth)
        groundTruth.emplace(firstFrame.T_world_camera);
    else if (options.tracker == Tracker::CpuIcp)
        cameraTracker.emplace(intrinsics, settings.depthRange.max);
    const bool modelColors = options.tracker == Tracker::CpuIcp;
    std::optional<Viewer> viewer;
    if (!options.headless)
        viewer.emplace(intrinsics);

    // The estimated camera poses of the frames in the placed volume, identified by the timestamps of
    // their depth images
    std::optional<TumTrajectoryWriter> trajectory;
    if (!options.trajectory.empty())
        trajectory.emplace(options.trajectory);

    gpu::Stopwatch frameTime(queue);
    gpu::Stopwatch cpuIcpTime(queue);
    // The pose of the first camera of the sequence in the volume, for the poses of the CPU ICP, set by
    // the frame that places the volume (see Pipeline::processFrame). The CPU ICP gives the pose of
    // every frame that the pipeline sees after that frame, which confirms the placement: the pipeline
    // never discards it.
    Eigen::Isometry3d T_volume_camera0 = Eigen::Isometry3d::Identity();
    // The pose of the camera of the frame, that of the last fused frame if the tracking of the frame
    // failed
    Eigen::Isometry3d T_volume_camera = Eigen::Isometry3d::Identity();
    HostModel model = emptyModel(intrinsics, modelColors);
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

        const VolumePlacement placementBefore = pipeline.placement();
        // The depth in metres, for the CPU ICP, the model agreement and the viewer
        cv::Mat depth;
        // Empty if the frame was not given to the pipeline because the CPU ICP failed
        std::optional<FrameResult> result;
        double cpuIcpMilliseconds = 0.;
        if (groundTruth) {
            // Until a frame places the volume, the pipeline places it, and the frames after that one
            // are given their poses (see GroundTruthPoses)
            const std::optional<Eigen::Isometry3d> pose = groundTruth->T_volume_camera(frame.T_world_camera);
            result = pipeline.processFrame(frame.view(), pose);
            if (!pose && result->fused)
                groundTruth->placeVolume(index, frame.T_world_camera, result->T_volume_camera);
            depth = metricDepth(frame.depth, frame.depthScale, settings.depthRange);
        } else if (cameraTracker) {
            cpuIcpTime.start();
            depth = metricDepth(frame.depth, frame.depthScale, settings.depthRange);
            const std::optional<Eigen::Isometry3d> T_camera0_camera =
                cameraTracker->track(frame, depth, model.colors, model.depth);
            cpuIcpMilliseconds = cpuIcpTime.elapsedMilliseconds();
            if (T_camera0_camera && placementBefore != VolumePlacement::None) {
                result = pipeline.processFrame(frame.view(), compose(T_volume_camera0, *T_camera0_camera));
            } else if (T_camera0_camera) {
                // Until a frame places the volume, the pipeline places it. The first camera is where the
                // pose of the frame puts it; the first frame is the first camera, without the rounding
                // of compose.
                result = pipeline.processFrame(frame.view());
                if (result->fused)
                    T_volume_camera0 = index == 0 ? result->T_volume_camera
                                                  : compose(result->T_volume_camera, T_camera0_camera->inverse());
            }
        } else {
            // Until the volume is placed, a frame with enough valid depths places it, the others are
            // tracked
            result = pipeline.processFrame(frame.view());
            depth = metricDepth(frame.depth, frame.depthScale, settings.depthRange);
        }

        // A frame whose tracking failed is not fused: at a wrong pose it would corrupt the model. The
        // pose and the model of the last fused frame stay, the model is still valid for tracking the
        // next frame, unless the pipeline discarded a provisional placement. The pipeline returns the
        // held pose; a frame that it did not see keeps the pose.
        if (result)
            T_volume_camera = result->T_volume_camera;
        const bool fused = result && result->fused;
        const VolumePlacement placement = pipeline.placement();
        if (fused) {
            model = download(queue, pipeline.model(), intrinsics, modelColors);
            printModelAgreement(depth, model.depth);
        } else {
            ++trackingFailures;
            std::cout << "Model agreement: skipped (tracking failed)" << std::endl;
        }
        if (trajectory)
            trajectory->write(frame.depthTimestamp, T_volume_camera, placement);

        // The pipeline predicts the model while the volume is placed
        if (viewer && placement != VolumePlacement::None)
            viewer->show(queue, pipeline, depth, model.depth);

        std::cout << "Frame: " << index << (fused ? " integrated" : " not integrated (tracking failed)") << '\n';
        if (placementBefore == VolumePlacement::Provisional && placement == VolumePlacement::None)
            std::cout << "Volume placement discarded: the frame, which has enough valid depths to place the volume, "
                         "was not tracked in the volume that an earlier frame placed; the next frame with enough "
                         "valid depths places it again\n";
        if (result && result->icp)
            printTracking(result->status, *result->icp);
        std::cout << "Frame time: " << frameTime.elapsedMilliseconds() << "ms" << '\n';
        if (options.tracker == Tracker::CpuIcp)
            std::cout << "ICP time: " << cpuIcpMilliseconds << "ms" << '\n';
        if (result && result->icp)
            std::cout << "ICP time: " << result->timings.icp << "ms" << '\n';
        if (result)
            std::cout << "Preprocessing time: " << result->timings.preprocessing << "ms" << '\n';
        // A frame that was not fused was neither integrated nor raycast
        if (fused)
            std::cout << "TSDF integration time: " << result->timings.integration << "ms" << '\n'
                      << "Raycast time: " << result->timings.raycast << "ms" << '\n'
                      << "Model pyramid time: " << result->timings.modelPyramid << "ms" << '\n';
        std::cout << std::flush;
    }
    std::cout << "Tracking failures: " << trackingFailures << " of " << frameCount << " frames" << std::endl;

    if (trajectory)
        trajectory->close();
    if (!options.slicesDir.empty()) {
        const std::vector<float> values = gpu::download<float>(queue, pipeline.volume().values());
        const auto resolution = static_cast<std::size_t>(settings.volume.resolution);
        writeVolumeSlices(values, resolution, resolution, resolution, options.slicesDir, "TSDFValues");
    }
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
