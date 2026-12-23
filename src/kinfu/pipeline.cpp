#include "kinfu/pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>

#include "icp_checks.hpp"
#include "kinfu/gpu/buffer.hpp"
#include "kinfu/gpu/error.hpp"
#include "kinfu/pose.hpp"

namespace kinfu {
namespace {

// The points in the camera frame that the valid (not NaN) depths of an image measure
struct ValidPoints {
    std::size_t count;
    Eigen::Vector3d centroid; // the origin if there are none
};

// The valid points of a depth image of the size of intrinsics, back-projected in double (see
// Intrinsics)
ValidPoints validPointsOf(std::span<const float> depth, const Intrinsics& intrinsics)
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
        return {0, Eigen::Vector3d::Zero()};
    return {valid, sum / static_cast<double>(valid)};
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
            .icp = Icp::buildProgram(context, device, extraOptions),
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
      icp_(device.context(), queue_, programs.icp, intrinsics, settings.icp),
      volume_(device.context(), queue_, programs.tsdfVolume, settings.volume),
      raycaster_(device.context(), queue_, programs.raycaster, intrinsics),
      model_(device.context(), intrinsics, raycaster_.vertices(), raycaster_.normals()),
      stopwatch_(queue_),
      constantVelocity_(settings.constantVelocity),
      minInlierRatio_(settings.icp.solver.minInlierRatio),
      minValidDepths_(requiredInliers(settings.icp.solver, std::int64_t{intrinsics.width} * intrinsics.height))
{
}

FrameResult Pipeline::processFrame(const DepthFrameView& frame,
                                   const std::optional<Eigen::Isometry3d>& T_volume_camera_override)
{
    // The kernels transform with the pose and its inverse, which Isometry3d::inverse() computes with the
    // transposed rotation: for any other matrix the integration and the raycast would disagree
    if (T_volume_camera_override && !isRigid(*T_volume_camera_override))
        throw std::invalid_argument("Pipeline: the pose of the frame must be a finite rigid transformation");
    // Only the tracking needs the pyramid of the frame. For the other frames, measurement() computes it.
    const bool track = !T_volume_camera_override && placement_ != VolumePlacement::None;
    StageTimings timings;
    stopwatch_.start();
    input_.upload(frame);
    currentComputed_ = false;
    if (track)
        computeCurrentPyramid();
    timings.preprocessing = stopwatch_.elapsedMilliseconds();

    Eigen::Isometry3d T_volume_camera;
    std::optional<IcpStatistics> icpStatistics;
    // Of the volume once the frame is fused
    VolumePlacement fusedPlacement = VolumePlacement::Confirmed;
    if (T_volume_camera_override) {
        T_volume_camera = *T_volume_camera_override;
        // The motion of the camera since the frame before is not measured
        initialGuess_ = Eigen::Isometry3d::Identity();
    } else if (!track) { // no volume is placed
        const std::optional<Eigen::Isometry3d> placed = poseCentringTheVolume();
        if (!placed)
            return {.T_volume_camera = Eigen::Isometry3d::Identity(),
                    .fused = false,
                    .status = TrackingStatus::NotEnoughCorrespondences,
                    .icp = std::nullopt,
                    .timings = timings};
        T_volume_camera = *placed;
        fusedPlacement = VolumePlacement::Provisional;
    } else {
        // The ICP is the only reader of these levels. Computed right before it, they cannot be those of an
        // earlier model, and a frame that is not tracked does without them. A frame that follows a failed
        // one computes them again from the same model.
        stopwatch_.start();
        preprocessing_.computeModel(model_);
        timings.modelPyramid = stopwatch_.elapsedMilliseconds();

        stopwatch_.start();
        const IcpResult tracked = icp_.track(current_, model_, initialGuess_);
        timings.icp = stopwatch_.elapsedMilliseconds();
        if (tracked.status != TrackingStatus::Ok) {
            // The motion of the camera in this frame is unknown
            initialGuess_ = Eigen::Isometry3d::Identity();
            if (shouldDiscardPlacement()) {
                volume_.clear();
                T_volume_model_ = Eigen::Isometry3d::Identity();
                placement_ = VolumePlacement::None;
                mostInliers_ = 0;
            }
            return {.T_volume_camera = T_volume_model_,
                    .fused = false,
                    .status = tracked.status,
                    .icp = tracked.statistics,
                    .timings = timings};
        }
        mostInliers_ = std::max(mostInliers_, tracked.statistics.inliers);
        const std::int64_t pixels = std::int64_t{intrinsics_.width} * intrinsics_.height;
        if (placement_ == VolumePlacement::Provisional && !modelHasInliersFor(pixels))
            fusedPlacement = VolumePlacement::Provisional;
        // Rigid: the ICP keeps the motion rigid, and compose re-orthonormalizes the product
        T_volume_camera = compose(T_volume_model_, tracked.T_prev_camera);
        if (constantVelocity_)
            initialGuess_ = tracked.T_prev_camera;
        icpStatistics = tracked.statistics;
    }

    stopwatch_.start();
    volume_.integrate(input_.depth(), input_.colors(), intrinsics_, T_volume_camera);
    timings.integration = stopwatch_.elapsedMilliseconds();

    stopwatch_.start();
    raycaster_.raycast(volume_, T_volume_camera);
    timings.raycast = stopwatch_.elapsedMilliseconds();
    T_volume_model_ = T_volume_camera;
    placement_ = fusedPlacement;
    return {.T_volume_camera = T_volume_camera,
            .fused = true,
            .status = TrackingStatus::Ok,
            .icp = icpStatistics,
            .timings = timings};
}

const VertexNormalPyramid::Level& Pipeline::measurement()
try {
    computeCurrentPyramid();
    // The commands of the other maps have finished when processFrame returns, so a caller can read those
    // through any queue. The same holds here.
    queue_.finish();
    return current_.level(0);
} catch (const cl::Error& error) {
    gpu::rethrow("computing the pyramid of the frame", error);
}

SurfaceMaps Pipeline::model() const
{
    return {raycaster_.depth(), raycaster_.vertices(), raycaster_.normals(), raycaster_.colors()};
}

void Pipeline::computeCurrentPyramid()
{
    if (currentComputed_)
        return;
    preprocessing_.computeCurrent(input_.depth(), current_);
    currentComputed_ = true;
}

std::optional<Eigen::Isometry3d> Pipeline::poseCentringTheVolume() const
{
    // From the depth that is fused, so that the placement does not depend on how the vertex maps are
    // computed. Only frames that try to place the volume need the centroid.
    const ValidPoints points = validPointsOf(gpu::download<float>(queue_, input_.depth()), intrinsics_);
    if (static_cast<double>(points.count) < minValidDepths_)
        return std::nullopt;
    Eigen::Isometry3d T_volume_camera = Eigen::Isometry3d::Identity();
    T_volume_camera.translation() = -points.centroid;
    return T_volume_camera;
}

bool Pipeline::modelHasInliersFor(std::int64_t validPoints) const
{
    return mostInliers_ > 0 && static_cast<double>(mostInliers_) >= minInlierRatio_ * static_cast<double>(validPoints);
}

bool Pipeline::shouldDiscardPlacement() const
{
    if (placement_ != VolumePlacement::Provisional)
        return false;
    // The valid depths, like for the placement, instead of the valid points of the ICP, which may have
    // failed on a coarser level
    const auto depth = gpu::download<float>(queue_, input_.depth());
    const std::int64_t valid = std::ranges::count_if(depth, [](float z) { return !std::isnan(z); });
    return static_cast<double>(valid) >= minValidDepths_ && !modelHasInliersFor(valid);
}

} // namespace kinfu
