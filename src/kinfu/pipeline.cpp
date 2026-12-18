#include "kinfu/pipeline.hpp"

#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>

#include "kinfu/gpu/buffer.hpp"
#include "kinfu/pose.hpp"

namespace kinfu {
namespace {

// The centroid of the points in the camera frame that the valid (not NaN) depths of an image of the
// size of intrinsics measure, the origin if no depth is valid. The points are back-projected in double
// (see Intrinsics).
Eigen::Vector3d centroidOfValidDepths(std::span<const float> depth, const Intrinsics& intrinsics)
{
    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    std::size_t valid = 0;
    std::size_t i = 0;
    for (int v = 0; v < intrinsics.height; ++v) {
        for (int u = 0; u < intrinsics.width; ++u, ++i) {
            const double z = depth[i];
            if (std::isnan(z))
                continue;
            sum += z * Eigen::Vector3d((u - double{intrinsics.cx}) / intrinsics.fx,
                                       (v - double{intrinsics.cy}) / intrinsics.fy, 1.);
            ++valid;
        }
    }
    if (valid == 0)
        return Eigen::Vector3d::Zero();
    return sum / static_cast<double>(valid);
}

// intrinsics, after checking that the raycast of a frame is bounded (Raycaster::checkSteps), before the
// components allocate their buffers
const Intrinsics& withBoundedRaycast(const Intrinsics& intrinsics, const Settings& settings)
{
    Raycaster::checkSteps(intrinsics, settings.volume.resolution);
    return intrinsics;
}

} // namespace

Pipeline::Programs Pipeline::Programs::build(const cl::Context& context, const cl::Device& device,
                                             std::string_view extraOptions)
{
    return {.inputFrame = InputFrame::buildProgram(context, device, extraOptions),
            .preprocessing = Preprocessing::buildProgram(context, device, extraOptions),
            .tsdfVolume = TsdfVolume::buildProgram(context, device, extraOptions),
            .raycaster = Raycaster::buildProgram(context, device, extraOptions)};
}

Pipeline::Pipeline(const gpu::Device& device, const Intrinsics& intrinsics, const Settings& settings)
    : Pipeline(device, Programs::build(device.context(), device.device()), intrinsics, settings)
{
}

Pipeline::Pipeline(const gpu::Device& device, const Programs& programs, const Intrinsics& intrinsics,
                   const Settings& settings)
    : queue_(device.queue()),
      intrinsics_(withBoundedRaycast(intrinsics, settings)),
      input_(device.context(), queue_, programs.inputFrame, intrinsics, settings.depthRange),
      preprocessing_(device.context(), queue_, programs.preprocessing, intrinsics),
      current_(device.context(), intrinsics),
      volume_(device.context(), queue_, programs.tsdfVolume, settings.volume),
      raycaster_(device.context(), queue_, programs.raycaster, intrinsics),
      stopwatch_(queue_)
{
}

FrameResult Pipeline::processFrame(const DepthFrameView& frame,
                                   const std::optional<Eigen::Isometry3d>& T_volume_camera_override)
{
    if (hasFusedFrame_ && !T_volume_camera_override)
        throw std::invalid_argument("Pipeline: every frame after the first needs its pose, the pipeline does not "
                                    "track the camera");
    // The kernels transform with the pose and its inverse, which Isometry3d::inverse() computes with the
    // transposed rotation: for any other matrix the integration and the raycast would disagree
    if (T_volume_camera_override && !isRigid(*T_volume_camera_override))
        throw std::invalid_argument("Pipeline: the pose of the frame must be a finite rigid transformation");
    StageTimings timings;
    stopwatch_.start();
    input_.upload(frame);
    preprocessing_.computeCurrent(input_.depth(), current_);
    timings.preprocessing = stopwatch_.elapsedMilliseconds();

    const Eigen::Isometry3d T_volume_camera =
        T_volume_camera_override ? *T_volume_camera_override : poseCentringTheVolume();

    stopwatch_.start();
    volume_.integrate(input_.depth(), input_.colors(), intrinsics_, T_volume_camera);
    timings.integration = stopwatch_.elapsedMilliseconds();
    hasFusedFrame_ = true;

    stopwatch_.start();
    raycaster_.raycast(volume_, T_volume_camera);
    timings.raycast = stopwatch_.elapsedMilliseconds();
    return {T_volume_camera, true, TrackingStatus::Ok, std::nullopt, timings};
}

SurfaceMaps Pipeline::measurement() const
{
    return {input_.depth(), current_.level(0).vertices, current_.level(0).normals, input_.colors()};
}

SurfaceMaps Pipeline::model() const
{
    return {raycaster_.depth(), raycaster_.vertices(), raycaster_.normals(), raycaster_.colors()};
}

Eigen::Isometry3d Pipeline::poseCentringTheVolume() const
{
    // From the depth that is fused, so that the placement does not depend on how the vertex maps are
    // computed. Only the first frame is downloaded for it, so its points are back-projected on the host.
    Eigen::Isometry3d T_volume_camera = Eigen::Isometry3d::Identity();
    T_volume_camera.translation() = -centroidOfValidDepths(gpu::download<float>(queue_, input_.depth()), intrinsics_);
    return T_volume_camera;
}

} // namespace kinfu
