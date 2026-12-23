#pragma once

#include <optional>
#include <string_view>

#include <CL/opencl.hpp>
#include <Eigen/Geometry>

#include "kinfu/depth_frame.hpp"
#include "kinfu/gpu/device.hpp"
#include "kinfu/gpu/stopwatch.hpp"
#include "kinfu/icp.hpp"
#include "kinfu/input_frame.hpp"
#include "kinfu/intrinsics.hpp"
#include "kinfu/preprocessing.hpp"
#include "kinfu/raycaster.hpp"
#include "kinfu/settings.hpp"
#include "kinfu/tracking_status.hpp"
#include "kinfu/tsdf_volume.hpp"
#include "kinfu/vertex_normal_pyramid.hpp"
#include "kinfu/volume_placement.hpp"

namespace kinfu {

// Wall-clock time of the stages of a frame [ms], each until the device has finished its commands. A
// stage that did not run took 0 ms.
struct StageTimings {
    // Upload and conversion of the frame and, if the pipeline tracks it, its vertex and normal pyramid
    double preprocessing = 0.;
    double modelPyramid = 0.; // levels 1.. of the pyramid of the model that the frame is tracked against
    double icp = 0.;          // tracking of the camera
    double integration = 0.;
    double raycast = 0.;
};

// fused == (status == Ok), and icp is set exactly when the pipeline tracked the frame: a frame that
// does not place the volume (see Pipeline::processFrame) is NotEnoughCorrespondences without it.
struct FrameResult {
    // The pose of the camera of the frame, that of the last fused frame if the tracking failed, the
    // identity if no volume is placed after the frame (Pipeline::placement() is None)
    Eigen::Isometry3d T_volume_camera = Eigen::Isometry3d::Identity();
    bool fused = false; // whether the frame was integrated into the volume
    // Of the tracking of the camera, Ok for a fused frame that the pipeline did not track
    TrackingStatus status = TrackingStatus::Ok;
    std::optional<IcpStatistics> icp; // of the tracking, if the pipeline tracked the camera
    StageTimings timings;
};

// Device images of a surface seen from the camera, of the size of the intrinsics and planar (see
// VertexNormalPyramid and Raycaster). The handles share the buffers of the pipeline, whose contents
// change with the next frame it processes.
struct SurfaceMaps {
    cl::Buffer depth;    // [m], NaN where there is no surface
    cl::Buffer vertices; // in the camera frame
    cl::Buffer normals;
    cl::Buffer colors; // RGB in [0, 1]
};

// KinectFusion: measures the surface in the depth frames of a moving camera, tracks the camera
// against the surface predicted from the volume, fuses the frames into a TSDF volume and predicts
// the surface that the camera sees from the volume. Owns its components and their device buffers.
// Not thread-safe.
class Pipeline {
public:
    // The programs of the components (see their buildProgram), built once per device
    struct Programs {
        cl::Program inputFrame;
        cl::Program preprocessing;
        cl::Program icp;
        cl::Program tsdfVolume;
        cl::Program raycaster;

        // extraOptions are appended to the build options of every program (e.g. -Werror)
        [[nodiscard]] static Programs build(const cl::Context& context, const cl::Device& device,
                                            std::string_view extraOptions = {});
    };

    // An empty volume for frames of a camera with intrinsics. Throws std::invalid_argument for invalid
    // intrinsics or settings, also for images too small for the pyramid of the tracking (see
    // Preprocessing) and if the raycast of a frame could take too long (see Raycaster::checkSteps),
    // and gpu::Error if the device cannot run the kernels or allocate the buffers.
    Pipeline(const gpu::Device& device, const Intrinsics& intrinsics, const Settings& settings);
    // With programs built by Programs::build for device
    Pipeline(const gpu::Device& device, const Programs& programs, const Intrinsics& intrinsics,
             const Settings& settings);
    // A copy would share the device buffers of the volume
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;
    Pipeline(Pipeline&&) = default;
    Pipeline& operator=(Pipeline&&) = default;
    ~Pipeline() = default;

    // Uploads frame, which has the size of the intrinsics (frame()), finds the pose T_volume_camera of
    // its camera, fuses the frame into the volume at that pose and predicts the surface from it
    // (model()).
    //
    // The pose is T_volume_camera_override if it is given, which must be a finite rigid
    // transformation (see isRigid in pose.hpp). A frame fused at a given pose confirms the placement
    // of the volume (placement()): the caller chose the frame of the volume.
    //
    // Without a given pose, a frame places the volume if none is placed: its camera is oriented like
    // the volume, which is centred on the centroid of the points that the valid depths of the frame
    // measure. A frame with fewer valid depths than the ICP needs inliers on level 0
    // (IcpSolverSettings::minInliers and minInlierFraction) does not place the volume: it is not
    // fused, its status is NotEnoughCorrespondences, and the next frame without a pose tries again.
    // That threshold is necessary for tracking the next frame against the model predicted from the
    // frame, but not sufficient: the next frame needs inliers on the coarser levels as well, and at
    // least IcpSolverSettings::minInlierRatio of its own valid points, which a frame that measures
    // much more than the placing frame does not reach. So the placement is provisional until a
    // later frame is fused into the volume, tracked or at a given pose, which confirms it.
    //
    // If the tracking of a frame fails while the placement is provisional, the frame is not fused, and
    // - the placement is discarded if the frame has enough valid depths to place the volume, whatever
    //   the cause of the failure (a placing frame that measured too little, a motion that the ICP does
    //   not follow): the volume is cleared and the model prediction forgotten, and the pose of the
    //   frame is the identity. The volume is then placed as before the first frame, by the next frame
    //   that has a given pose or, without one, enough valid depths. The failing frame does not place
    //   the volume itself, so that a frame whose tracking fails is never fused. Where every frame has
    //   enough valid depths to place the volume but none can be tracked in the volume that the frame
    //   before it placed, placements and discards alternate frame by frame to the end of the sequence.
    // - the placement stays if the frame has fewer valid depths (a dropout): it could not be tracked in
    //   any volume, so its failure says nothing about the placement. The pose and the model
    //   prediction of the frame that placed the volume stay, and the next frame is tracked against
    //   that prediction.
    //
    // Every other frame without a pose is tracked: the ICP (see Icp) estimates the motion of its
    // camera from the camera of the model prediction, starting from no motion or, with
    // Settings::constantVelocity, from the motion of the frame before if that frame was tracked. If
    // the tracking of a frame fails (status not Ok) and the placement is not discarded, the frame is
    // not fused: the pose and the model prediction of the last fused frame stay. After a failure the
    // tracking of the next frame starts from no motion. A rejected frame (std::invalid_argument, for
    // an invalid pose or a frame of another size) changes nothing. After a gpu::Error the state of the
    // pipeline is unspecified: it must be rebuilt.
    [[nodiscard]] FrameResult processFrame(const DepthFrameView& frame,
                                           const std::optional<Eigen::Isometry3d>& T_volume_camera_override = {});

    // The last frame that was processed, fused or not, as it is fused: its depth in metres and its
    // colors. The next frame replaces the contents of its buffers. Undefined before the first frame.
    [[nodiscard]] const InputFrame& frame() const { return input_; }
    // The surface measured in the last frame: the vertex and normal maps of level 0 of its pyramid,
    // which the preprocessing computes from the depth of the frame after a bilateral filter (see
    // Preprocessing). The tracking needs the pyramid, the fusion does not: for a frame that was not
    // tracked, the first call computes it. The next frame replaces the contents of the maps. Undefined
    // before the first frame.
    [[nodiscard]] const VertexNormalPyramid::Level& measurement();
    // The surface predicted from the volume at the pose of the last fused frame, which the next frame
    // is tracked against. Undefined while no volume is placed.
    [[nodiscard]] SurfaceMaps model() const;
    [[nodiscard]] const TsdfVolume& volume() const { return volume_; }
    // Whether the volume is placed, after the last frame (see processFrame). The poses of the frames
    // of a discarded placement are in a volume frame of their own.
    [[nodiscard]] VolumePlacement placement() const { return placement_; }

private:
    // The pose of the camera of the measured frame that places the volume as described at processFrame,
    // empty if the frame has too few valid depths
    [[nodiscard]] std::optional<Eigen::Isometry3d> poseCentringTheVolume() const;
    // Computes current_ from the last frame, unless it is computed already
    void computeCurrentPyramid();

    cl::CommandQueue queue_;
    Intrinsics intrinsics_;
    InputFrame input_;
    Preprocessing preprocessing_;
    VertexNormalPyramid current_;  // of the last frame, once computeCurrentPyramid has computed it
    bool currentComputed_ = false; // whether it has since the frame was uploaded
    Icp icp_;
    TsdfVolume volume_;
    Raycaster raycaster_;
    // Of the model prediction: level 0 are the maps of raycaster_, the other levels are computed for each
    // frame that is tracked
    VertexNormalPyramid model_;
    gpu::Stopwatch stopwatch_;
    bool constantVelocity_;
    double minValidDepths_; // that a frame needs to place the volume, see processFrame
    VolumePlacement placement_ = VolumePlacement::None;
    // The pose of the last fused frame, which the model is predicted from; the identity while no
    // volume is placed
    Eigen::Isometry3d T_volume_model_ = Eigen::Isometry3d::Identity();
    // The start of the tracking of the next frame, see processFrame
    Eigen::Isometry3d initialGuess_ = Eigen::Isometry3d::Identity();
};

} // namespace kinfu
