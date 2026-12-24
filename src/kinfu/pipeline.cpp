#include "kinfu/pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>

#include "icp_checks.hpp"
#include "kinfu/gpu/buffer.hpp"
#include "kinfu/gpu/error.hpp"
#include "kinfu/pose.hpp"
#include "relocalizer.hpp"

namespace kinfu {
namespace {

// The frames in a row that have to be fused after a failure or after a pose was replaced until tracked poses are
// trusted again, see Pipeline::processFrame. A pose that is slightly wrong contradicts the model only after some
// frames, and after some more the model contains them and agrees.
constexpr int kCheckedFrames = 10;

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
      minValidDepths_(requiredInliers(settings.icp.solver, std::int64_t{intrinsics.width} * intrinsics.height)),
      relocalizer_(settings.relocalization
                       ? std::make_unique<Relocalizer>(device.context(), queue_, programs.preprocessing, programs.icp,
                                                       programs.raycaster, intrinsics, current_)
                       : nullptr)
{
}

// Defined where Relocalizer is complete
Pipeline::Pipeline(Pipeline&&) noexcept = default;
Pipeline& Pipeline::operator=(Pipeline&&) noexcept = default;
Pipeline::~Pipeline() = default;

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
    bool relocalized = false;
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
                    .relocalized = false,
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
        IcpResult tracked = icp_.track(current_, model_, initialGuess_);
        timings.icp = stopwatch_.elapsedMilliseconds();
        const bool searches = relocalizer_ && placement_ == VolumePlacement::Confirmed;
        const bool suspicious = searches && framesToCheck_ == 0 && tracked.status == TrackingStatus::Ok &&
                                relocalizer_->isSuspicious(tracked.statistics);
        if (searches && (framesToCheck_ > 0 || suspicious || tracked.status != TrackingStatus::Ok)) {
            stopwatch_.start();
            std::optional<Eigen::Isometry3d> T_volume_tracked;
            if (tracked.status == TrackingStatus::Ok) {
                T_volume_tracked = compose(T_volume_model_, tracked.T_prev_camera);
                // Of a suspicious frame only the colors are compared: where something has moved, the depths disagree
                // at the right pose, too
                const bool right = suspicious
                                       ? !relocalizer_->colorsContradict(volume_, frame.bgr, *T_volume_tracked)
                                       : relocalizer_->trusts(volume_, {frame.bgr, afterFailure_}, *T_volume_tracked,
                                                              tracked.statistics);
                if (!right)
                    tracked.status = TrackingStatus::Implausible;
            }
            const bool failed = tracked.status != TrackingStatus::Ok;
            if (failed) {
                framesToCheck_ = kCheckedFrames;
                afterFailure_ = true;
            }
            // A suspicious pose that the colors do not contradict stays unless the search finds a better one
            if (failed || suspicious) {
                if (const std::optional<IcpResult> found = relocalize({frame.bgr, afterFailure_}, T_volume_tracked)) {
                    framesToCheck_ = kCheckedFrames;
                    tracked = *found;
                    relocalized = true;
                }
            }
            timings.relocalization = stopwatch_.elapsedMilliseconds();
        }
        if (tracked.status != TrackingStatus::Ok) {
            lost_ = true;
            // The motion of the camera in this frame is unknown
            initialGuess_ = Eigen::Isometry3d::Identity();
            if (shouldDiscardPlacement()) {
                volume_.clear();
                if (relocalizer_)
                    relocalizer_->volumeCleared();
                T_volume_model_ = Eigen::Isometry3d::Identity();
                placement_ = VolumePlacement::None;
                mostInliers_ = 0;
            }
            return {.T_volume_camera = T_volume_model_,
                    .fused = false,
                    .relocalized = false,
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
        // After a failure it is the motion of several frames, and from the pose where a camera was found a
        // correction
        if (constantVelocity_)
            initialGuess_ = lost_ || relocalized ? Eigen::Isometry3d::Identity() : tracked.T_prev_camera;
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
    lost_ = false;
    framesToCheck_ = std::max(framesToCheck_ - 1, 0);
    afterFailure_ = afterFailure_ && framesToCheck_ > 0;
    if (relocalizer_)
        relocalizer_->frameFused(T_volume_camera, icpStatistics);
    return {.T_volume_camera = T_volume_camera,
            .fused = true,
            .relocalized = relocalized,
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

std::optional<IcpResult> Pipeline::relocalize(const QueryFrame& frame,
                                              const std::optional<Eigen::Isometry3d>& T_volume_tracked)
{
    const std::optional<Eigen::Isometry3d> found = frame.afterFailure
                                                       ? relocalizer_->find(volume_, frame, T_volume_tracked)
                                                       : relocalizer_->findBetter(volume_, frame, *T_volume_tracked);
    if (!found)
        return std::nullopt;
    raycaster_.raycast(volume_, *found);
    preprocessing_.computeModel(model_);
    const IcpResult tracked = icp_.track(current_, model_, Eigen::Isometry3d::Identity());
    if (tracked.status == TrackingStatus::Ok && relocalizer_->confirms(volume_, frame, *found, tracked)) {
        T_volume_model_ = *found;
        return tracked;
    }
    // The prediction of the last fused frame again
    raycaster_.raycast(volume_, T_volume_model_);
    return std::nullopt;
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
