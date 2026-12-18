#pragma once

#include <filesystem>
#include <fstream>
#include <string>

#include <Eigen/Geometry>

namespace kinfu::app {

// Writes the estimated camera poses T_volume_camera of the frames of a sequence as a trajectory in
// the format of the TUM RGB-D benchmark: a line "timestamp tx ty tz qx qy qz qw" per frame.
class TumTrajectoryWriter {
public:
    // Creates the file with a header. Throws std::runtime_error if it cannot be created.
    explicit TumTrajectoryWriter(const std::filesystem::path& path);

    // Appends the pose of the frame with the given timestamp, with the digits a double needs to be
    // read back exactly
    void write(const std::string& timestamp, const Eigen::Isometry3d& T_volume_camera);

    // Completes the file. Throws std::runtime_error if it could not be written completely.
    void close();

private:
    std::filesystem::path path_;
    std::ofstream file_;
};

} // namespace kinfu::app
