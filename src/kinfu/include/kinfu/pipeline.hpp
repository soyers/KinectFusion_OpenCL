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

namespace kinfu {

// Wall-clock time of the stages of a frame [ms], each until the device has finished its commands. A
// stage that did not run took 0 ms.
struct StageTimings {
    double preprocessing = 0.; // upload and conversion of the frame, its vertex and normal pyramid
    double integration = 0.;
    double raycast = 0.;
};

struct FrameResult {
    Eigen::Isometry3d T_volume_camera = Eigen::Isometry3d::Identity(); // the pose of the camera of the frame
    bool fused = false; // whether the frame was integrated into the volume
    // Of the tracking of the camera, Ok if the pipeline did not track it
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

// KinectFusion: measures the surface in the depth frames of a moving camera, fuses them into a TSDF
// volume and predicts the surface that the camera sees from the volume. Owns its components and
// their device buffers. Not thread-safe.
class Pipeline {
public:
    // The programs of the components (see their buildProgram), built once per device
    struct Programs {
        cl::Program inputFrame;
        cl::Program preprocessing;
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

    // Measures the surface in frame, which has the size of the intrinsics (measurement()), fuses it
    // into the volume at the pose T_volume_camera of its camera and predicts the surface from that
    // pose (model()). The pose is T_volume_camera_override if it is given, which must be a finite
    // rigid transformation (see isRigid in pose.hpp). Without it, the first frame places the volume:
    // its camera is oriented like the volume, which is centred on the centroid of the points that the
    // valid depths of the frame measure. The pipeline does not track the camera, so a later frame
    // without a pose is rejected. A rejected frame (std::invalid_argument, also for an invalid pose or
    // a frame of another size) changes nothing.
    [[nodiscard]] FrameResult processFrame(const DepthFrameView& frame,
                                           const std::optional<Eigen::Isometry3d>& T_volume_camera_override = {});

    // The surface measured in the last frame: its depth in metres, as it is fused, and the vertex and
    // normal maps of level 0 of its pyramid, which the preprocessing computes from the depth after a
    // bilateral filter (see Preprocessing). Undefined before the first frame.
    [[nodiscard]] SurfaceMaps measurement() const;
    // The surface predicted from the volume at the pose of the last fused frame. Undefined before the
    // first frame.
    [[nodiscard]] SurfaceMaps model() const;
    [[nodiscard]] const TsdfVolume& volume() const { return volume_; }

private:
    // The pose of the camera of the measured frame that places the volume as described at processFrame
    [[nodiscard]] Eigen::Isometry3d poseCentringTheVolume() const;

    cl::CommandQueue queue_;
    Intrinsics intrinsics_;
    InputFrame input_;
    Preprocessing preprocessing_;
    VertexNormalPyramid current_; // of the last frame
    TsdfVolume volume_;
    Raycaster raycaster_;
    gpu::Stopwatch stopwatch_;
    bool hasFusedFrame_ = false;
};

} // namespace kinfu
