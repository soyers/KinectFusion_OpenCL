#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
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

class Relocalizer;
struct QueryFrame;

// Wall-clock time of the stages of a frame [ms], each until the device has finished its commands. A
// stage that did not run took 0 ms.
struct StageTimings {
    // Upload and conversion of the frame and, if the pipeline tracks it, its vertex and normal pyramid
    double preprocessing = 0.;
    double modelPyramid = 0.; // levels 1.. of the pyramid of the model that the frame is tracked against
    double icp = 0.;          // tracking of the camera
    // Check of the tracked pose of a frame that is tracked much worse than usual or follows a failure or a replaced
    // pose, search for the camera, and tracking from the pose found (see Pipeline::processFrame)
    double relocalization = 0.;
    double integration = 0.;
    double raycast = 0.;
};

// fused == (status == Ok), and icp is set exactly when the pipeline tracked the frame: a frame that
// does not place the volume (see Pipeline::processFrame) is NotEnoughCorrespondences without it.
struct FrameResult {
    // The pose of the camera of the frame, that of the last fused frame if the tracking failed, the
    // identity if no volume is placed after the frame (Pipeline::placement() is None)
    Eigen::Isometry3d T_volume_camera = Eigen::Isometry3d::Identity();
    bool fused = false;       // whether the frame was integrated into the volume
    // Whether the camera was found in the volume, after its tracking failed or ended at a pose that explains the
    // frame clearly worse
    bool relocalized = false;
    // Of the tracking of the camera, Ok for a fused frame that the pipeline did not track
    TrackingStatus status = TrackingStatus::Ok;
    // Of the tracking, if the pipeline tracked the camera: that from the pose found if it was relocalized
    std::optional<IcpStatistics> icp;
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
    Pipeline(Pipeline&&) noexcept;
    Pipeline& operator=(Pipeline&&) noexcept;
    ~Pipeline();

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
    //
    // That placement is provisional. The next frames need inliers on the coarser levels as well, and at
    // least IcpSolverSettings::minInlierRatio of their own valid points, which a model of a few valid
    // depths cannot give to a frame that measures much more. The pipeline remembers the most inliers
    // (on level 0) of a frame that was tracked in the placement:
    // - A tracked frame confirms the placement once they are minInlierRatio of all pixels: no frame can
    //   need more. A confirmed placement is never discarded, although the camera can still move until too
    //   little of the model is in view.
    // - If the tracking of a frame fails before that, the placement is discarded if the frame has enough
    //   valid depths to place the volume, and no frame was tracked yet or the most inliers are less than
    //   minInlierRatio of the valid depths of the frame. The volume is cleared, the model prediction
    //   forgotten, and the pose of the frame is the identity. The volume is placed as before the first
    //   frame, by the next frame with a given pose or enough valid depths; the failing frame does not
    //   place it, so that a frame whose tracking fails is never fused.
    // - Otherwise the placement stays: a frame with too few valid depths (a dropout) could not be tracked
    //   in any volume, and one for which the model has given enough inliers before failed for another
    //   reason. So the scan of a small object, which stays provisional, can survive a failure, but not
    //   that of a frame that measures much more than the object.
    //
    // Every other frame without a pose is tracked: the ICP (see Icp) estimates the motion of its
    // camera from the camera of the model prediction, starting from no motion or, with
    // Settings::constantVelocity, from the motion of the frame before if that frame was tracked from the
    // one before it. If the tracking of a frame fails (status not Ok) and the placement is not discarded,
    // the frame is not fused: the pose and the model prediction of the last fused frame stay. After a
    // failure the tracking of the next frame starts from no motion.
    //
    // With Settings::relocalization, a failure in a confirmed placement does not end there. The pipeline
    // searches the volume for the camera, from the places where it has been and from the last one turned by
    // up to a few tens of degrees. If it finds the camera, it tracks the frame again, against the model
    // predicted from the pose found, and fuses it if that succeeds (FrameResult::relocalized). Otherwise the
    // frame is not fused, with the status of the first tracking, and the search is repeated for the next
    // frame that fails. After a failure a wrong pose is more likely than before it, and would corrupt the
    // model. So until ten frames in a row have been fused, a tracked pose is Implausible, which is a failure,
    // if the model there does not agree with the measured depth, if the surface could slide along the model, like
    // a plane or an edge, or if the frame determines the pose badly (IcpStatistics::minEigenvalueRatio) and much
    // worse than the frame that was tracked last, if there is one.
    // Neither such a pose nor one that is found is accepted if the colors of the model there contradict those of
    // the frame. A frame or a part of the model without colors, or with little contrast in them, contradicts
    // nothing. But a surface seen by frames with and by frames without colors is too dark in the model, and can.
    // Nor is a pose found while the model also agrees with the frame at another one, such as the one that the frame
    // was tracked to and that it does not determine. So a camera that has gone back to another part of the model can
    // stay lost until its view no longer fits the pose of the last fused frame.
    //
    // The tracking can also end at a wrong pose without a failure before. So a pose that is tracked with far fewer
    // inliers among its points or a far larger residual than is usual in the sequence is compared as well, but in the
    // colors only: if they contradict, it is Implausible. The depths of a scene in which something has moved do not
    // agree at the right pose either. If only the depths do not agree, the pipeline searches as well, and a pose found
    // replaces the tracked one if the model there agrees with clearly more of the frame. The next nine frames are
    // then checked as after a failure, but more of them may be behind the model, where something was taken away.
    // Otherwise the tracked pose stays, as it does without a search if nearly nothing of the frame is behind the model
    // or nearly nothing in front of it: then something can have been added or taken away.
    //
    // A rejected frame (std::invalid_argument, for an invalid pose or a frame of another size) changes
    // nothing. After a gpu::Error the state of the pipeline is unspecified: it must be rebuilt.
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
    // Whether a frame tracked in the placement had the inliers that a frame with validPoints needs
    [[nodiscard]] bool modelHasInliersFor(std::int64_t validPoints) const;
    // Whether the failure of the current frame discards the placement, see processFrame
    [[nodiscard]] bool shouldDiscardPlacement() const;
    // Computes current_ from the last frame, unless it is computed already
    void computeCurrentPyramid();
    // Searches for the camera of the current frame, whose tracking failed or ended at a suspicious pose, and
    // tracks it from the pose found. If that succeeds, model_ and T_volume_model_ are the prediction from that
    // pose, otherwise they stay. T_volume_tracked: the pose that the tracking ended at, unless it failed by itself.
    [[nodiscard]] std::optional<IcpResult> relocalize(const QueryFrame& frame,
                                                      const std::optional<Eigen::Isometry3d>& T_volume_tracked);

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
    double minInlierRatio_; // IcpSolverSettings::minInlierRatio
    double minValidDepths_; // that a frame needs to place the volume, see processFrame
    VolumePlacement placement_ = VolumePlacement::None;
    std::int64_t mostInliers_ = 0; // of a frame tracked in the placement, 0 before the first one
    // The pose of the last fused frame, which the model is predicted from; the identity while no
    // volume is placed
    Eigen::Isometry3d T_volume_model_ = Eigen::Isometry3d::Identity();
    // The start of the tracking of the next frame, see processFrame
    Eigen::Isometry3d initialGuess_ = Eigen::Isometry3d::Identity();
    std::unique_ptr<Relocalizer> relocalizer_; // empty without Settings::relocalization
    bool lost_ = false;                        // whether the tracking of the last frame failed
    int framesToCheck_ = 0;                    // fused frames until tracked poses are trusted again
    bool afterFailure_ = false;                // whether the tracking has failed since they were trusted last
};

} // namespace kinfu
