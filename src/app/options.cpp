#include "options.hpp"

#include <array>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

#include <CLI/CLI.hpp>

#include "kinfu/tsdf_volume.hpp"

namespace kinfu::app {
namespace {

constexpr std::array kTrackers{Tracker::GroundTruth, Tracker::CpuIcp, Tracker::OpenclIcp};

// The name of a tracker on the command line
std::string nameOf(Tracker tracker)
{
    switch (tracker) {
    case Tracker::GroundTruth:
        return "gt";
    case Tracker::CpuIcp:
        return "cpu";
    case Tracker::OpenclIcp:
        return "opencl";
    }
    throw std::invalid_argument("unknown tracker");
}

// The tracker of a name that nameOf returns
Tracker trackerNamed(std::string_view name)
{
    for (const Tracker tracker : kTrackers) {
        if (name == nameOf(tracker))
            return tracker;
    }
    throw std::invalid_argument("unknown tracker " + std::string(name));
}

void requireFinite(std::string_view option, float value)
{
    if (!std::isfinite(value))
        throw std::invalid_argument(std::string(option) + " must be a finite number");
}

void requirePositive(std::string_view option, float value)
{
    if (!(value > 0.f))
        throw std::invalid_argument(std::string(option) + " must be positive");
    requireFinite(option, value);
}

// Rejects the values that the library would reject only after the device has been set up and the
// first frame has been read, with the names of the options
void validate(const Options& options)
{
    requirePositive("--fx", options.camera.fx);
    requirePositive("--fy", options.camera.fy);
    requireFinite("--cx", options.camera.cx);
    requireFinite("--cy", options.camera.cy);
    requirePositive("--depth-scale", options.camera.depthScale);
    const DepthRange& depthRange = options.settings.depthRange;
    if (!(depthRange.min >= 0.f))
        throw std::invalid_argument("--depth-min must not be negative");
    requireFinite("--depth-min", depthRange.min);
    requireFinite("--depth-truncation", depthRange.max);
    if (!(depthRange.max > depthRange.min))
        throw std::invalid_argument("--depth-truncation must be larger than --depth-min");
    const TsdfSettings& volume = options.settings.volume;
    if (volume.resolution < 1 || volume.resolution > TsdfVolume::kMaxResolution)
        throw std::invalid_argument("--volume-res must be in the range 1.." +
                                    std::to_string(TsdfVolume::kMaxResolution));
    requirePositive("--volume-size", volume.size);
    requirePositive("--tsdf-max-trunc", volume.maxTruncation);
    requirePositive("--tsdf-min-trunc", volume.minTruncation);
    requirePositive("--tsdf-max-weight", volume.maxWeight);
}

} // namespace

std::variant<Options, HelpRequest> parseCommandLine(int argc, const char* const argv[])
{
    Options options;
    Camera& camera = options.camera;
    Settings& settings = options.settings;
    CLI::App app("Reconstructs a sequence of the TUM RGB-D benchmark with KinectFusion on an OpenCL device",
                 "kinect_fusion");

    app.add_option("-i,--input", options.input, "Folder of the sequence")->capture_default_str();
    app.add_option("-f,--filename", options.associationFile,
                   "Association file, relative to the folder of the sequence or absolute")
        ->capture_default_str();

    // The pixel coordinates of Intrinsics: 0 at the centre of the first pixel
    app.add_option("--fx", camera.fx, "Horizontal focal length of the depth camera in pixels")->capture_default_str();
    app.add_option("--fy", camera.fy, "Vertical focal length of the depth camera in pixels")->capture_default_str();
    app.add_option("--cx", camera.cx, "Horizontal coordinate of the principal point in pixels")->capture_default_str();
    app.add_option("--cy", camera.cy, "Vertical coordinate of the principal point in pixels")->capture_default_str();
    app.add_option("--depth-scale", camera.depthScale, "Units of the depth images per metre")->capture_default_str();

    std::string tracker = nameOf(options.tracker);
    CLI::Option* trackerOption =
        app.add_option("--tracker", tracker,
                       "Source of the camera poses: opencl tracks the camera with the ICP of the pipeline on the "
                       "OpenCL device, cpu with the ICP of OpenCV, gt uses the ground truth poses of the sequence")
            ->check(CLI::IsMember({nameOf(Tracker::GroundTruth), nameOf(Tracker::CpuIcp), nameOf(Tracker::OpenclIcp)}))
            ->capture_default_str();
    // The name of the option before --tracker, which the scripts use
    const auto useIcp = [&tracker](const bool& enabled) {
        tracker = nameOf(enabled ? Tracker::CpuIcp : Tracker::GroundTruth);
    };
    app.add_option_function<bool>("--use-icp", useIcp, "1 is --tracker cpu, 0 is --tracker gt")
        ->excludes(trackerOption);

    app.add_option("--volume-res", settings.volume.resolution,
                   "Resolution of the voxel grid (1.." + std::to_string(TsdfVolume::kMaxResolution) + ")")
        ->capture_default_str();
    app.add_option("--volume-size", settings.volume.size, "Size of the voxel grid in metres")->capture_default_str();
    app.add_option("--depth-min", settings.depthRange.min, "Measured depths up to this one in metres are invalid")
        ->capture_default_str();
    app.add_option("--depth-truncation", settings.depthRange.max,
                   "Measured depths beyond this one in metres are invalid")
        ->capture_default_str();
    app.add_option("--tsdf-max-trunc", settings.volume.maxTruncation,
                   "Truncation of the TSDF behind the surface in metres")
        ->capture_default_str();
    app.add_option("--tsdf-min-trunc", settings.volume.minTruncation,
                   "Truncation of the TSDF in front of the surface in metres")
        ->capture_default_str();
    app.add_option("--tsdf-max-weight", settings.volume.maxWeight, "Largest accumulated weight of a voxel")
        ->capture_default_str();

    app.add_flag("--headless", options.headless, "Do not open any windows");
    app.add_option("--max-frames", options.maxFrames, "Number of frames to process (0: all)")->capture_default_str();
    app.add_option("--slices-dir", options.slicesDir,
                   "Folder for the TSDF slice images written at the end (empty: none)")
        ->capture_default_str();
    app.add_option("--trajectory", options.trajectory,
                   "File for the estimated camera pose of every frame in the TUM RGB-D format (empty: none)");
    app.add_option("--opencl-device", options.openclDevice,
                   "OpenCL device to use, by a part of its name (empty: the device named by the environment "
                   "variable KINFU_OPENCL_DEVICE, otherwise the first GPU, otherwise the first device)");

    try {
        app.parse(argc, argv);
    } catch (const CLI::CallForHelp&) {
        return HelpRequest{app.help()};
    } catch (const CLI::ParseError& error) {
        throw std::invalid_argument(std::string(error.what()) + " (--help lists the options)");
    }
    options.tracker = trackerNamed(tracker);
    validate(options);
    return options;
}

std::string describe(const Options& options)
{
    const Settings& settings = options.settings;
    std::ostringstream text;
    text << "input: " << options.input << '\n'
         << "filename: " << options.associationFile << '\n'
         << "fx: " << options.camera.fx << '\n'
         << "fy: " << options.camera.fy << '\n'
         << "cx: " << options.camera.cx << '\n'
         << "cy: " << options.camera.cy << '\n'
         << "depth-scale: " << options.camera.depthScale << '\n'
         << "tracker: " << nameOf(options.tracker) << '\n'
         << "volume-res: " << settings.volume.resolution << '\n'
         << "volume-size: " << settings.volume.size << '\n'
         << "depth-min: " << settings.depthRange.min << '\n'
         << "depth-truncation: " << settings.depthRange.max << '\n'
         << "tsdf-max-trunc: " << settings.volume.maxTruncation << '\n'
         << "tsdf-min-trunc: " << settings.volume.minTruncation << '\n'
         << "tsdf-max-weight: " << settings.volume.maxWeight << '\n'
         << "headless: " << (options.headless ? "yes" : "no") << '\n'
         << "max-frames: " << options.maxFrames << '\n'
         << "slices-dir: " << options.slicesDir << '\n'
         << "trajectory: " << options.trajectory << '\n'
         << "opencl-device: " << options.openclDevice << '\n';
    return text.str();
}

} // namespace kinfu::app
