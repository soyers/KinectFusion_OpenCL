#include "viewpoints.hpp"

#include <algorithm>
#include <utility>

#include "pose_distance.hpp"

namespace kinfu {
namespace {

// Of the spacing, when the capacity is exceeded
constexpr double kGrowth = 1.25;

} // namespace

void Viewpoints::add(const Eigen::Isometry3d& T_volume_camera)
{
    addTo(poses_, T_volume_camera);
    // Ends: once the spacing exceeds the extent of the path and half a turn, one pose covers all others
    while (poses_.size() > kCapacity) {
        growth_ *= kGrowth;
        std::vector<Eigen::Isometry3d> thinned;
        for (const Eigen::Isometry3d& pose : poses_)
            addTo(thinned, pose);
        poses_ = std::move(thinned);
    }
}

void Viewpoints::clear()
{
    poses_.clear();
    growth_ = 1.;
}

void Viewpoints::addTo(std::vector<Eigen::Isometry3d>& poses, const Eigen::Isometry3d& T_volume_camera) const
{
    const bool covered = std::ranges::any_of(poses, [&](const Eigen::Isometry3d& pose) {
        return isWithin(pose, T_volume_camera, growth_ * kSpacing, growth_ * kSpacingDeg);
    });
    if (!covered)
        poses.push_back(T_volume_camera);
}

} // namespace kinfu
