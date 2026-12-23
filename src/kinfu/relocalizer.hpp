#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include <CL/opencl.hpp>
#include <Eigen/Geometry>

#include "kinfu/icp.hpp"
#include "kinfu/intrinsics.hpp"
#include "kinfu/preprocessing.hpp"
#include "kinfu/raycaster.hpp"
#include "kinfu/tsdf_volume.hpp"
#include "kinfu/vertex_normal_pyramid.hpp"

#include "depth_consistency.hpp"
#include "viewpoints.hpp"

namespace kinfu {

// Finds the camera of a frame in the volume when its motion is unknown, because the tracking has failed.
//
// The search starts from the places where the camera has been (Viewpoints), and from the last one turned
// about its axes, for a camera that turned too fast to be tracked. It predicts a small depth image of the
// volume for each of them, once for all frames of a loss, during which the volume does not change. For a
// frame it aligns the frame with the model from the few views most similar to it, first with wide gates,
// then with narrow ones, and keeps the pose that explains most of the frame.
//
// A frame fused at a wrong pose corrupts the model for good, a frame that is not found only delays the
// scan. So a pose is only accepted if the model there agrees with the frame and the frame determines the
// pose, and none is if two alignments end at different poses. To notice a second place of the same shape, one
// alignment starts at another place than the others. What cannot be told apart is a place of the same shape as
// another one that has not been mapped: the colors are not compared.
//
// Works on the coarsest level of the pyramid of the frame that is detailed enough and owns the components
// and maps for images of that size, so it changes neither the volume nor the maps of the caller. The same
// calls find the same poses. Not thread-safe.
class Relocalizer {
public:
    // The programs are those of the components, built for the device of queue. current is the pyramid that
    // holds the vertex and normal maps of the frame when one of the functions below that judge a frame is
    // called, whose maps are shared, for images of the size of intrinsics. Throws like the constructors of
    // the components.
    Relocalizer(const cl::Context& context, const cl::CommandQueue& queue, const cl::Program& preprocessing,
                const cl::Program& icp, const cl::Program& raycaster, const Intrinsics& intrinsics,
                const VertexNormalPyramid& current);

    // To be called when a frame was fused into the volume at the rigid pose T_volume_camera, with the
    // statistics of its tracking if it was tracked
    void frameFused(const Eigen::Isometry3d& T_volume_camera, const std::optional<IcpStatistics>& tracking);
    // To be called when the volume was cleared: forgets where the camera was
    void volumeCleared();

    // Whether the frame can be fused at the pose T_volume_camera that it was tracked to from the last one: the
    // model there agrees with it, and it does not determine the pose much worse than the last tracked frame
    [[nodiscard]] bool trusts(const TsdfVolume& volume, const Eigen::Isometry3d& T_volume_camera,
                              const IcpStatistics& tracking);
    // The pose T_volume_camera of the camera of the frame, accurate enough for the tracking to start from
    // it, or nothing if it is not found. volume is unchanged since the last call of frameFused.
    [[nodiscard]] std::optional<Eigen::Isometry3d> find(const TsdfVolume& volume);
    // Whether tracked, the result Ok of the tracking of the frame against the model predicted from the pose
    // that find returned, is still that pose and meets the same conditions
    [[nodiscard]] bool confirms(const TsdfVolume& volume, const Eigen::Isometry3d& T_volume_found,
                                const IcpResult& tracked);

private:
    // What a camera at a pose sees of the volume
    struct View {
        Eigen::Isometry3d T_volume_camera;
        std::vector<float> depth; // of the size of viewIntrinsics_
    };
    // A pose that a frame was aligned to, and the number of its pixels that agree with the model
    struct Candidate {
        Eigen::Isometry3d T_volume_camera;
        std::int64_t agreeing;
    };

    Relocalizer(const cl::Context& context, const cl::CommandQueue& queue, const cl::Program& preprocessing,
                const cl::Program& icp, const cl::Program& raycaster, const Intrinsics& intrinsics, int level,
                const VertexNormalPyramid& current);

    void renderViews(const TsdfVolume& volume);
    // The poses to align the frame from: of the views most similar to it, and of the most similar one at
    // another place
    [[nodiscard]] std::vector<Eigen::Isometry3d> startsFor(const std::vector<float>& measured) const;
    // The pose that explains the frame, aligned from T_volume_camera
    [[nodiscard]] std::optional<Candidate> alignFrom(const TsdfVolume& volume, const std::vector<float>& measured,
                                                     Eigen::Isometry3d T_volume_camera);
    // Aligns the frame with the model predicted from T_volume_camera
    [[nodiscard]] IcpResult align(Icp& icp, const TsdfVolume& volume, const Eigen::Isometry3d& T_volume_camera);
    // How the depth of the frame agrees with the one that the volume shows a camera at the pose
    [[nodiscard]] DepthConsistency consistencyAt(const TsdfVolume& volume, const std::vector<float>& measured,
                                                 const Eigen::Isometry3d& T_volume_camera);
    // The depth of the frame
    [[nodiscard]] std::vector<float> measuredDepth() const;

    cl::CommandQueue queue_;
    Intrinsics intrinsics_; // of the images that are aligned
    Intrinsics viewIntrinsics_;
    Preprocessing preprocessing_;
    Raycaster raycaster_;
    Raycaster viewRaycaster_;
    VertexNormalPyramid current_; // level 0 is a level of the pyramid of the caller
    VertexNormalPyramid model_;   // level 0 are the maps of raycaster_
    Icp wideIcp_;
    Icp narrowIcp_;
    Viewpoints viewpoints_;
    std::optional<Eigen::Isometry3d> lastPose_; // of the last fused frame
    std::vector<View> views_;                   // of the volume since then, empty until find needs them
    // IcpStatistics::minEigenvalueRatio of the last frame that was tracked, empty before the first one
    std::optional<double> lastEigenvalueRatio_;
};

} // namespace kinfu
