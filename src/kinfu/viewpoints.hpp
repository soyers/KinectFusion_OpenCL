#pragma once

#include <cstddef>
#include <vector>

#include <Eigen/Geometry>

namespace kinfu {

// The places a camera has been to: poses spread over its path, so that every pose of the path was within a
// spacing in translation and rotation of one of them when it was added. Their number is bounded. When it is
// exceeded, the spacing grows and the poses are thinned, so that they still cover the whole path, only less
// densely.
class Viewpoints {
public:
    // Bounds the time that the Relocalizer needs to predict their views. On a path that exceeds it, the spacing
    // can exceed the offset that the alignment of the Relocalizer reaches, and a camera that comes back is
    // found less reliably.
    static constexpr std::size_t kCapacity = 64;
    // The initial spacing, less than that offset
    static constexpr double kSpacing = 0.15;    // [m]
    static constexpr double kSpacingDeg = 10.;

    // Adds the rigid pose T_volume_camera, unless a pose that is there is within the spacing
    void add(const Eigen::Isometry3d& T_volume_camera);
    // Forgets all poses and restores the initial spacing
    void clear();

    // In the order in which they were added
    [[nodiscard]] const std::vector<Eigen::Isometry3d>& poses() const { return poses_; }

private:
    // Adds the pose unless it is within the current spacing of one of poses
    void addTo(std::vector<Eigen::Isometry3d>& poses, const Eigen::Isometry3d& T_volume_camera) const;

    std::vector<Eigen::Isometry3d> poses_;
    double growth_ = 1.; // of the spacing since clear
};

} // namespace kinfu
