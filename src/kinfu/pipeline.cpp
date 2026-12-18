#include "kinfu/pipeline.hpp"

#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

#include "kinfu/gpu/buffer.hpp"
#include "kinfu/pose.hpp"

namespace kinfu {
namespace {

// The centroid of the valid (not NaN) vertices of a planar vertex map, the origin if none is valid
Eigen::Vector3d centroidOfValidVertices(std::span<const float> vertices)
{
    const std::size_t pixels = vertices.size() / 3;
    Eigen::Vector3d sum = Eigen::Vector3d::Zero();
    std::size_t valid = 0;
    for (std::size_t i = 0; i < pixels; ++i) {
        const Eigen::Vector3d vertex(vertices[i], vertices[i + pixels], vertices[i + 2 * pixels]);
        if (!vertex.hasNaN()) {
            sum += vertex;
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
    return {InputFrame::buildProgram(context, device, extraOptions),
            SurfaceMeasurement::buildProgram(context, device, extraOptions),
            TsdfVolume::buildProgram(context, device, extraOptions),
            Raycaster::buildProgram(context, device, extraOptions)};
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
      surface_(device.context(), queue_, programs.surfaceMeasurement, intrinsics, settings.normalDerivativeTruncation),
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
    surface_.compute(input_.depth());
    timings.surfaceMeasurement = stopwatch_.elapsedMilliseconds();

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
    return {input_.depth(), surface_.vertices(), surface_.normals(), input_.colors()};
}

SurfaceMaps Pipeline::model() const
{
    return {raycaster_.depth(), raycaster_.vertices(), raycaster_.normals(), raycaster_.colors()};
}

Eigen::Isometry3d Pipeline::poseCentringTheVolume() const
{
    Eigen::Isometry3d T_volume_camera = Eigen::Isometry3d::Identity();
    T_volume_camera.translation() = -centroidOfValidVertices(gpu::download<float>(queue_, surface_.vertices()));
    return T_volume_camera;
}

} // namespace kinfu
