#pragma once

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <Eigen/Geometry>

#include "kinfu/volume_placement.hpp"

namespace kinfu::app {

// Writes the estimated camera poses T_volume_camera of the frames of a sequence as a trajectory in
// the format of the TUM RGB-D benchmark: a line "timestamp tx ty tz qx qy qz qw" per frame. The poses
// are in the frame of the volume, so only the frames in a placed volume have a line (see
// Pipeline::processFrame), which the format allows. The lines of the frames in a provisional
// placement are held until it is confirmed or the sequence ends, and dropped if it is discarded:
// the trajectory never mixes the poses of two placements.
class TumTrajectoryWriter {
public:
    // Creates the file with a header. Throws std::runtime_error if it cannot be created.
    explicit TumTrajectoryWriter(const std::filesystem::path& path);

    // The pose of the frame with the given timestamp, with placement the placement of the volume
    // after the frame: None drops the held lines and adds none, Provisional holds the line in memory
    // (the scan of a small object can stay provisional to the end), Confirmed writes the held lines and
    // this one. A line has the digits a double needs to be read back exactly.
    void write(const std::string& timestamp, const Eigen::Isometry3d& T_volume_camera, VolumePlacement placement);

    // Writes the held lines and completes the file. Throws std::runtime_error if it could not be
    // written completely.
    void close();

private:
    struct Line {
        std::string timestamp;
        Eigen::Isometry3d T_volume_camera;
    };

    void writeLine(const Line& line);
    void writeHeldLines();

    std::filesystem::path path_;
    std::ofstream file_;
    std::vector<Line> held_; // of the frames in a provisional placement
};

} // namespace kinfu::app
