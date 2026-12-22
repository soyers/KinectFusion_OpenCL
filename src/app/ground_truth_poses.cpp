#include "ground_truth_poses.hpp"

#include <stdexcept>

#include "kinfu/pose.hpp"

namespace kinfu::app {

GroundTruthPoses::GroundTruthPoses(const Eigen::Isometry3d& T_world_camera0)
    : T_camera0_world_(T_world_camera0.inverse())
{
}

std::optional<Eigen::Isometry3d> GroundTruthPoses::T_volume_camera(const Eigen::Isometry3d& T_world_camera) const
{
    if (!T_volume_camera0_)
        return std::nullopt;
    return compose(*T_volume_camera0_, T_camera0_camera(T_world_camera));
}

void GroundTruthPoses::placeVolume(std::size_t index, const Eigen::Isometry3d& T_world_camera,
                                   const Eigen::Isometry3d& T_volume_camera_placed)
{
    if (T_volume_camera0_)
        throw std::logic_error("GroundTruthPoses::placeVolume: the volume is placed already");
    T_volume_camera0_ = index == 0
                            ? T_volume_camera_placed
                            : compose(T_volume_camera_placed, T_camera0_camera(T_world_camera).inverse());
}

Eigen::Isometry3d GroundTruthPoses::T_camera0_camera(const Eigen::Isometry3d& T_world_camera) const
{
    return compose(T_camera0_world_, T_world_camera);
}

} // namespace kinfu::app
