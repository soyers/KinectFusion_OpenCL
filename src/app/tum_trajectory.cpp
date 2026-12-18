#include "tum_trajectory.hpp"

#include <iomanip>
#include <limits>
#include <stdexcept>

namespace kinfu::app {

TumTrajectoryWriter::TumTrajectoryWriter(const std::filesystem::path& path) : path_(path), file_(path)
{
    if (!file_.is_open())
        throw std::runtime_error("Unable to write " + path_.string());
    file_ << "# estimated camera poses T_volume_camera\n"
          << "# timestamp tx ty tz qx qy qz qw\n"
          << std::setprecision(std::numeric_limits<double>::max_digits10);
}

void TumTrajectoryWriter::write(const std::string& timestamp, const Eigen::Isometry3d& T_volume_camera,
                                VolumePlacement placement)
{
    switch (placement) {
    case VolumePlacement::None:
        held_.clear();
        break;
    case VolumePlacement::Provisional:
        held_.push_back({timestamp, T_volume_camera});
        break;
    case VolumePlacement::Confirmed:
        writeHeldLines();
        writeLine({timestamp, T_volume_camera});
        break;
    }
}

void TumTrajectoryWriter::close()
{
    writeHeldLines();
    file_.close();
    if (file_.fail())
        throw std::runtime_error("Unable to write " + path_.string());
}

void TumTrajectoryWriter::writeLine(const Line& line)
{
    const Eigen::Vector3d t = line.T_volume_camera.translation();
    const Eigen::Quaterniond q = Eigen::Quaterniond(line.T_volume_camera.linear()).normalized();
    file_ << line.timestamp << ' ' << t.x() << ' ' << t.y() << ' ' << t.z() << ' ' << q.x() << ' ' << q.y() << ' '
          << q.z() << ' ' << q.w() << '\n';
}

void TumTrajectoryWriter::writeHeldLines()
{
    for (const Line& line : held_)
        writeLine(line);
    held_.clear();
}

} // namespace kinfu::app
