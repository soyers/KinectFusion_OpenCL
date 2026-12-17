#pragma once

#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

#include <Eigen/Geometry>
#include <opencv2/core.hpp>

#include "kinfu/input_frame.hpp"

namespace kinfu::app {

// A frame of a TUM RGB-D sequence as its files store it.
struct TumFrame {
    // Of the depth image, in seconds as written in the association file. It identifies the frame in
    // trajectory files.
    std::string depthTimestamp;
    cv::Mat depth;                    // CV_16UC1, 1 / depthScale m per unit, 0 where there is no measurement
    cv::Mat bgr;                      // CV_8UC3, colors in BGR order, of the size of depth
    float depthScale;                 // raw depth units per metre
    Eigen::Isometry3d T_world_camera; // ground truth pose of the camera

    // The images as the reconstruction reads them, valid as long as this frame
    [[nodiscard]] DepthFrameView view() const;
};

// The frames of a TUM RGB-D sequence listed in an association file. Every line that is not blank and
// does not start with '#' describes a frame:
//   <pose time> tx ty tz qx qy qz qw <depth time> <depth file> <color time> <color file>
// as written by data/downloadFreiburg.py, with the files relative to the folder of the sequence.
class TumDataset {
public:
    // Raw depth units per metre of the depth images of the benchmark
    static constexpr float kDepthScale = 5000.f;

    // Reads the association file, relative to folder unless it is absolute, of a sequence whose depth
    // images have depthScale units per metre. Throws std::runtime_error if it cannot be read or a line
    // is malformed and std::invalid_argument if depthScale is not positive.
    TumDataset(const std::filesystem::path& folder, const std::filesystem::path& associationFile,
               float depthScale = kDepthScale);

    [[nodiscard]] std::size_t size() const { return entries_.size(); }

    // Reads the frame of the given index, in the order of the association file. Throws
    // std::out_of_range for an index beyond the frames and std::runtime_error if an image cannot be
    // read.
    [[nodiscard]] TumFrame frame(std::size_t index) const;

private:
    struct Entry {
        std::string depthTimestamp;
        std::filesystem::path depthFile;
        std::filesystem::path colorFile;
        Eigen::Isometry3d T_world_camera;
    };

    std::filesystem::path folder_;
    float depthScale_;
    std::vector<Entry> entries_;
};

} // namespace kinfu::app
