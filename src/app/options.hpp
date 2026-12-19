#pragma once

#include <cstddef>
#include <string>
#include <variant>

#include "kinfu/intrinsics.hpp"
#include "kinfu/settings.hpp"

#include "tum_dataset.hpp"

namespace kinfu::app {

// Where the poses of the cameras come from
enum class Tracker {
    GroundTruth, // the poses of the sequence
    CpuIcp,      // the ICP of OpenCV, see CpuIcp
    OpenclIcp    // the ICP of the pipeline on the OpenCL device, see Pipeline::processFrame
};

// The camera of the sequence, by default the camera of the fr1 sequences of the TUM RGB-D benchmark.
// The size of the images comes from the sequence.
struct Camera {
    float fx = 517.3f; // see Intrinsics
    float fy = 516.5f;
    float cx = 318.6f;
    float cy = 255.3f;
    float depthScale = TumDataset::kDepthScale; // raw depth units per metre

    // The intrinsics of the camera for its images of width x height pixels
    [[nodiscard]] Intrinsics intrinsics(int width, int height) const { return {fx, fy, cx, cy, width, height}; }
};

// The options of the executable, with their defaults
struct Options {
    std::string input = "data/rgbd_dataset_freiburg1_xyz"; // folder of the sequence
    std::string associationFile = "rgbd_assoc_poses.txt";  // relative to input or absolute
    Camera camera;
    Tracker tracker = Tracker::OpenclIcp;
    Settings settings;
    bool headless = false;            // no windows
    std::size_t maxFrames = 0;        // the number of frames to process, 0: all
    std::string slicesDir = "slices"; // for the TSDF slices written at the end, empty: none
    std::string trajectory;           // file for the estimated camera poses, empty: none
    std::string openclDevice;         // a part of the name of the device, empty: see openclDevice in main
};

// --help was given
struct HelpRequest {
    std::string text; // the help text with all options
};

// Parses the command line of the executable. Throws std::invalid_argument for unknown options and
// invalid values, with a message that names the option.
[[nodiscard]] std::variant<Options, HelpRequest> parseCommandLine(int argc, const char* const argv[]);

// The options for the log, one "name: value" line each, named as on the command line
[[nodiscard]] std::string describe(const Options& options);

} // namespace kinfu::app
