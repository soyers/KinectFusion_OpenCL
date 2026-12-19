#pragma once

#include <cstddef>
#include <optional>

#include <Eigen/Geometry>

namespace kinfu::app {

// The poses that the application gives the pipeline when the camera follows the ground truth of a
// sequence. The ground truth poses T_world_camera are in the frame of the motion capture of the
// sequence, the poses of the pipeline T_volume_camera in the frame of its volume, which the first frame
// that the pipeline fuses without a pose places (see Pipeline::processFrame). A frame gets the pose of
// the first camera of the sequence in the volume, moved by the motion of the ground truth from the
// first camera to the camera of the frame.
//
// Every frame after the one that placed the volume gets a pose, and a frame fused at a given pose
// confirms the placement: the pipeline never discards it. That is why the volume is placed once
// (placeVolume) and the pose of a frame does not depend on Pipeline::placement().
class GroundTruthPoses {
public:
    // For a sequence whose first frame has the ground truth pose T_world_camera0
    explicit GroundTruthPoses(const Eigen::Isometry3d& T_world_camera0);

    // The pose T_volume_camera that the pipeline is given for the frame with the ground truth pose
    // T_world_camera. Empty until a frame has placed the volume (placeVolume): that frame and the ones
    // before it are processed without a pose.
    [[nodiscard]] std::optional<Eigen::Isometry3d> T_volume_camera(const Eigen::Isometry3d& T_world_camera) const;

    // Records that the pipeline placed the volume with the frame of the given index and ground truth
    // pose T_world_camera, and fused it at the pose T_volume_camera_placed. That is the first frame
    // that the pipeline fused without a pose, which is not necessarily the first frame of the sequence:
    // a frame with too few valid depths does not place the volume. The first frame of the sequence is
    // the first camera itself, so its pose is kept as given, not as a product that rounds. Throws
    // std::logic_error if the volume is placed already.
    void placeVolume(std::size_t index, const Eigen::Isometry3d& T_world_camera,
                     const Eigen::Isometry3d& T_volume_camera_placed);

private:
    // The pose of the camera of a frame relative to the first camera
    [[nodiscard]] Eigen::Isometry3d T_camera0_camera(const Eigen::Isometry3d& T_world_camera) const;

    Eigen::Isometry3d T_camera0_world_;
    std::optional<Eigen::Isometry3d> T_volume_camera0_; // empty until the volume is placed
};

} // namespace kinfu::app
