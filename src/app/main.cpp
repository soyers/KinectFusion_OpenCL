// kinect_fusion: reconstructs a sequence of the TUM RGB-D benchmark with the kinfu library. The camera
// follows the ground truth poses of the sequence or is tracked by the ICP of the pipeline. For every
// frame the program reports how well the model explains the measured depth, the tracking and the stage
// timings.
#include <algorithm>
#include <cstddef>
#include <exception>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include <Eigen/Geometry>

#include "kinfu/gpu/buffer.hpp"
#include "kinfu/gpu/device.hpp"
#include "kinfu/gpu/stopwatch.hpp"
#include "kinfu/intrinsics.hpp"
#include "kinfu/pipeline.hpp"

#include "ground_truth_poses.hpp"
#include "model_agreement.hpp"
#include "options.hpp"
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

// Prints how well the model predicted from the pose of a frame explains the depth measured in it, with
// 8 significant digits, so that comparisons of runs are not limited by the printed precision
void printModelAgreement(const cl::CommandQueue& queue, const Pipeline& pipeline)
{
    const ModelAgreement agreement = modelAgreement(gpu::download<float>(queue, pipeline.frame().depth()),
                                                    gpu::download<float>(queue, pipeline.model().depth));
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

    // The first frame tells the image size, and its ground truth pose is the origin of the others
    const TumFrame firstFrame = dataset.frame(0);
    const Intrinsics intrinsics = options.camera.intrinsics(firstFrame.depth.cols, firstFrame.depth.rows);
    // Before the device is opened: a build without the viewer refuses the windows at once
    std::optional<Viewer> viewer;
    if (!options.headless)
        viewer.emplace(intrinsics);

    const gpu::Device device = openclDevice(options.openclDevice);
    printDevice(device);
    const cl::CommandQueue& queue = device.queue();
    const Settings& settings = options.settings;
    Pipeline pipeline(device, intrinsics, settings);
    // The poses that the ground truth gives the pipeline, which tracks the camera itself otherwise
    std::optional<GroundTruthPoses> groundTruth;
    if (options.tracker == Tracker::GroundTruth)
        groundTruth.emplace(firstFrame.T_world_camera);

    // The estimated camera poses of the frames in the placed volume, identified by the timestamps of
    // their depth images
    std::optional<TumTrajectoryWriter> trajectory;
    if (!options.trajectory.empty())
        trajectory.emplace(options.trajectory);

    gpu::Stopwatch frameTime(queue);
    // The pose of the camera of the frame. If its tracking failed, that of the last fused frame, or the
    // identity if the placement of the volume is discarded
    Eigen::Isometry3d T_volume_camera = Eigen::Isometry3d::Identity();
    std::size_t trackingFailures = 0;
    std::size_t relocalizations = 0;
    for (std::size_t index = 0; index < frameCount; ++index) {
        frameTime.start();
        const TumFrame frame = dataset.frame(index);
        // The pipeline is set up for the size of the first frame. A frame of another size ends the run, with
        // a message that names the frame, before the pipeline sees it
        if (frame.depth.cols != intrinsics.width || frame.depth.rows != intrinsics.height)
            throw std::runtime_error("Frame " + std::to_string(index) + " has " + std::to_string(frame.depth.cols) +
                                     " x " + std::to_string(frame.depth.rows) + " pixels, the first frame " +
                                     std::to_string(intrinsics.width) + " x " + std::to_string(intrinsics.height) +
                                     ": all frames of a sequence must have the same size");

        const VolumePlacement placementBefore = pipeline.placement();
        // With the ground truth, the pipeline is given the pose of every frame after the one that places the
        // volume. Without a pose it places the volume with a frame with enough valid depths and tracks the
        // frames after that one.
        std::optional<Eigen::Isometry3d> givenPose;
        if (groundTruth)
            givenPose = groundTruth->T_volume_camera(frame.T_world_camera);
        const FrameResult result = pipeline.processFrame(frame.view(), givenPose);
        if (groundTruth && !givenPose && result.fused)
            groundTruth->placeVolume(index, frame.T_world_camera, result.T_volume_camera);

        // A frame whose tracking failed is not fused: at a wrong pose it would corrupt the model. Unless
        // the pipeline discarded a provisional placement, the pose and the model of the last fused frame
        // stay, and the model is still valid for tracking the next frame.
        T_volume_camera = result.T_volume_camera;
        const bool fused = result.fused;
        const VolumePlacement placement = pipeline.placement();
        if (fused) {
            printModelAgreement(queue, pipeline);
        } else {
            ++trackingFailures;
            std::cout << "Model agreement: skipped (tracking failed)" << std::endl;
        }
        if (result.relocalized)
            ++relocalizations;
        if (trajectory)
            trajectory->write(frame.depthTimestamp, T_volume_camera, placement);

        // The pipeline predicts the model while the volume is placed
        if (viewer && placement != VolumePlacement::None)
            viewer->show(queue, pipeline);

        std::cout << "Frame: " << index << (fused ? " integrated" : " not integrated (tracking failed)")
                  << (result.relocalized ? " (relocalized)" : "") << '\n';
        if (placementBefore == VolumePlacement::Provisional && placement == VolumePlacement::None)
            std::cout << "Volume placement discarded: the frame, which has enough valid depths to place the volume, "
                         "was not tracked in the volume that an earlier frame placed; the next frame with enough "
                         "valid depths places it again\n";
        if (result.icp)
            printTracking(result.status, *result.icp);
        std::cout << "Frame time: " << frameTime.elapsedMilliseconds() << "ms" << '\n';
        std::cout << "Preprocessing time: " << result.timings.preprocessing << "ms" << '\n';
        // The pyramid of the model is computed for the tracking only
        if (result.icp)
            std::cout << "Model pyramid time: " << result.timings.modelPyramid << "ms" << '\n'
                      << "ICP time: " << result.timings.icp << "ms" << '\n';
        // Only after the tracking has failed or got much worse, the pipeline checks the pose or searches for the camera
        if (result.timings.relocalization > 0.)
            std::cout << "Relocalization time: " << result.timings.relocalization << "ms" << '\n';
        // A frame that was not fused was neither integrated nor raycast
        if (fused)
            std::cout << "TSDF integration time: " << result.timings.integration << "ms" << '\n'
                      << "Raycast time: " << result.timings.raycast << "ms" << '\n';
        std::cout << std::flush;
    }
    std::cout << "Tracking failures: " << trackingFailures << " of " << frameCount << " frames" << std::endl;
    std::cout << "Relocalized frames: " << relocalizations << std::endl;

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
