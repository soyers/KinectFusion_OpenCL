#include "relocalizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <numbers>
#include <span>
#include <utility>

#include "camera.hpp"
#include "color_consistency.hpp"
#include "depth_consistency.hpp"
#include "kinfu/gpu/buffer.hpp"
#include "kinfu/icp_settings.hpp"
#include "kinfu/pose.hpp"
#include "pose_distance.hpp"
#include "visible_motion.hpp"

namespace kinfu {
namespace {

// The images that are aligned have at least this number of pixels, if the images of the frames do: 160 x 120
// for a Kinect, where a pixel covers about as much of a surface 1.5 m away as a voxel of the default volume
constexpr std::size_t kMinPixels = 160 * 90;
// The views are this number of levels coarser
constexpr int kViewLevel = kPyramidLevels - 1;

// Around the last pose, the views turn left and right and up and down in kTurns steps of kTurnDeg each, less
// than the alignment reaches (see wideSettings)
constexpr int kTurns = 2;
constexpr double kTurnDeg = 12.;
// The views of all places and turns
constexpr int kMaxViews = static_cast<int>(Viewpoints::kCapacity) + (2 * kTurns + 1) * (2 * kTurns + 1);

// Limit of the difference of two depths in the comparison of a view with the frame [m], also taken where
// the view has none: what differs more is not the same surface
constexpr float kMaxDifference = 0.3f;
// The views that the frame is aligned from, which bound the time of a search, and the least distance
// between them. One more is at another place, at least kOtherPlace from all of them: if the frame can be
// aligned there as well, the search must notice it.
constexpr std::size_t kStarts = 3;
constexpr double kMinStartDistance = 0.05; // [m]
constexpr double kMinStartDistanceDeg = 5.;
constexpr double kOtherPlace = 0.4; // [m]
constexpr double kOtherPlaceDeg = 30.;
// The alignments of a frame. The pyramid and the ICP take all of them in one launch, which takes little longer
// than for one, and the host waits once per step for all of them. Each raycast is a launch of its own: one for
// all of them was not faster.
constexpr int kAlignments = static_cast<int>(kStarts) + 1;

// Of the pixels of a frame, those that must have a depth for a search. It is the share of inliers that
// confirms the placement of a volume.
constexpr double kMinMeasured = 0.1;
// Of the measured pixels, those that the model must predict: a small overlap can be explained by many poses
constexpr double kMinPredicted = 0.3;
// Of these, those that agree and those behind the model, see DepthConsistency
constexpr double kMinAgreeing = 0.8;
constexpr double kMaxBehind = 0.05;
// The same without a failure of the tracking before (see QueryFrame). What has been taken away since it was mapped is
// no reason to refuse the pose then: at right poses of thinned recordings, up to 0.085 of the pixels were behind the
// model. After a failure, mirrored frames and frames of fr1/desk that drifted away were accepted with this limit.
constexpr double kMaxBehindWithoutFailure = 0.1;
// The colors contradict if their correlation is less (see correlateColors). In four sequences it was at least 0.58
// where the camera was and at most 0.36 with the colors of another place. In a model that drift has smeared it falls
// to 0.37 at poses that the depth accepts, but these were 0.15 m off as well. Of frames that are tracked much worse
// than usual, which are compared with Surroundings::Compared, it was at least 0.43 at right poses, but for two that
// were almost 0.1 m off.
constexpr double kMinCorrelation = 0.38;
// The last step of an alignment that has settled
constexpr double kMaxLastStep = 0.02; // [m]
constexpr double kMaxLastStepDeg = 1.;
// Of the normal equations (IcpStatistics::minEigenvalueRatio). A frame with a smaller ratio, like the view of
// a plane, can slide along the model.
constexpr double kMinEigenvalueRatio = 1e-3;
// Of the ratio of the last tracked frame, the least that a tracked frame needs, if that is less: a scene that
// has been tracked so far is tracked on after a single bad frame. This holds for the ratio only: a scene along which
// the frame can slide is not.
constexpr double kMinEigenvalueShare = 0.5;
// The least share of any motion that must be visible in the frame, see leastVisibleMotion. The noise of the model
// raises the ratio above its limit for an edge between two planes, and in the first frames for a plane. This share
// stays about 0 there: 7 of 1543 poses that had slid passed the limit. Right poses in a weak scene are close to it,
// down to 2.1e-4. It does not replace the ratio: mirrored frames, which the volume does not show, reach 2e-3 with a
// ratio of 4e-4.
constexpr double kMinVisibleMotion = 1.5e-4;
// Two poses farther apart are different answers
constexpr double kMaxAmbiguity = 0.1; // [m]
constexpr double kMaxAmbiguityDeg = 5.;

// The tracking of a frame is suspicious if it has less than this share of the usual ratio of inliers, or more than
// this multiple of the usual residual. In thinned sequences one of them was true at all 15 steps from a right to a
// wrong pose and at 2% of the right frames.
constexpr double kMinInlierShare = 0.75;
constexpr double kMaxRmseGrowth = 2.;
// The weight of a frame in what is usual, which follows a camera that moves on to another part of the scene and
// remembers the frames before a wrong pose for some frames
constexpr double kQualityWeight = 0.05;
// A pose explains a suspicious frame clearly better than the tracked one if the model there agrees with this many
// times the pixels. In thinned recordings, only 5 poses found where the model did not agree at the tracked one had a
// smaller gain: 2 were nearer to the ground truth, 1 was farther away, and 2 were the tracked pose again, 5 and 9 mm
// away.
constexpr double kMinGain = 1.1;
// Where something was only added to the scene or only taken away, less than this share of the predicted pixels is
// behind the model at the right pose, or less than this in front of it. This was so at 826 of 890 right poses of
// suspicious frames, but also at 70 of 153 wrong ones.
constexpr double kMinOnBothSides = 0.03;

int searchLevel(const Intrinsics& intrinsics)
{
    int level = kPyramidLevels - 1;
    // Very narrow images have enough pixels, but no pyramid of their own on a coarse level
    while (level > 0 && (pixelCount(intrinsics.level(level)) < kMinPixels ||
                         pixelCount(intrinsics.level(level + kPyramidLevels - 1)) == 0))
        --level;
    return level;
}

// The settings of the search do not depend on those of the tracking, by which the pose found is checked again
//
// From a view, the camera can be 0.25 m and 15 degrees away. The coarse levels, on which the depth edges move
// fewer pixels, do most of the work.
IcpSettings wideSettings()
{
    IcpSettings settings;
    settings.iterations = {5, 10, 5};
    settings.maxDistance = 0.25f;
    settings.maxAngleDeg = 40.f;
    settings.solver.maxTranslation = 1.;
    settings.solver.maxRotationDeg = 60.;
    settings.solver.minInlierRatio = 0.05;
    return settings;
}

// The motions that remain after that are those between two frames
IcpSettings narrowSettings()
{
    IcpSettings settings;
    settings.iterations = {10, 5, 0};
    return settings;
}

double share(std::int64_t part, std::int64_t whole)
{
    return whole > 0 ? static_cast<double>(part) / static_cast<double>(whole) : 0.;
}

// Whether the alignment that ended with step has settled
bool isSettled(const IcpResult& step)
{
    return isWithin(step.T_prev_camera, Eigen::Isometry3d::Identity(), kMaxLastStep, kMaxLastStepDeg);
}

// Whether two poses at which the model agrees with the frame are different answers
bool areDifferent(const Eigen::Isometry3d& a, const Eigen::Isometry3d& b)
{
    return !isWithin(a, b, kMaxAmbiguity, kMaxAmbiguityDeg);
}

// Whether the model agrees with the frame
bool agrees(const DepthConsistency& consistency, bool afterFailure)
{
    return share(consistency.predicted, consistency.measured) >= kMinPredicted &&
           share(consistency.agreeing, consistency.predicted) >= kMinAgreeing &&
           share(consistency.behind, consistency.predicted) <= (afterFailure ? kMaxBehind : kMaxBehindWithoutFailure);
}

// Whether the colors contradict, by the result of correlateColors
bool contradicts(const std::optional<double>& correlation)
{
    return correlation && *correlation < kMinCorrelation;
}

// Whether what does not agree can be a change of the scene instead of an error of the pose
bool canBeAChange(const DepthConsistency& consistency)
{
    const std::int64_t inFront = consistency.predicted - consistency.agreeing - consistency.behind;
    return share(std::min(consistency.behind, inFront), consistency.predicted) < kMinOnBothSides;
}

} // namespace

Relocalizer::Relocalizer(const cl::Context& context, const cl::CommandQueue& queue, const cl::Program& preprocessing,
                         const cl::Program& icp, const cl::Program& raycaster, const Intrinsics& intrinsics,
                         const VertexNormalPyramid& current)
    : Relocalizer(context, queue, preprocessing, icp, raycaster, intrinsics, searchLevel(validated(intrinsics)),
                  current)
{
}

Relocalizer::Relocalizer(const cl::Context& context, const cl::CommandQueue& queue, const cl::Program& preprocessing,
                         const cl::Program& icp, const cl::Program& raycaster, const Intrinsics& intrinsics, int level,
                         const VertexNormalPyramid& current)
    : queue_(queue),
      frameIntrinsics_(intrinsics),
      level_(level),
      intrinsics_(intrinsics.level(level)),
      viewIntrinsics_(intrinsics_.level(kViewLevel)),
      preprocessing_(context, queue, preprocessing, intrinsics_),
      raycaster_(context, queue, raycaster, intrinsics_, kAlignments),
      viewRaycaster_(context, queue, raycaster, viewIntrinsics_, kMaxViews),
      current_(context, intrinsics_, current.level(level).vertices, current.level(level).normals),
      model_(context, intrinsics_, raycaster_.vertices(), raycaster_.normals(), kAlignments),
      wideIcp_(context, queue, icp, intrinsics_, wideSettings(), kAlignments),
      narrowIcp_(context, queue, icp, intrinsics_, narrowSettings(), kAlignments)
{
}

void Relocalizer::frameFused(const Eigen::Isometry3d& T_volume_camera, const std::optional<IcpStatistics>& tracking)
{
    viewpoints_.add(T_volume_camera);
    lastPose_ = T_volume_camera;
    views_.clear();
    if (!tracking)
        return;
    lastEigenvalueRatio_ = tracking->minEigenvalueRatio;
    const TrackingQuality quality{share(tracking->inliers, tracking->validPoints), tracking->rmse};
    if (!usualQuality_)
        usualQuality_ = quality;
    usualQuality_->inlierRatio += kQualityWeight * (quality.inlierRatio - usualQuality_->inlierRatio);
    usualQuality_->rmse += kQualityWeight * (quality.rmse - usualQuality_->rmse);
}

void Relocalizer::volumeCleared()
{
    viewpoints_.clear();
    lastPose_.reset();
    views_.clear();
    lastEigenvalueRatio_.reset();
    usualQuality_.reset();
}

bool Relocalizer::trusts(const TsdfVolume& volume, const QueryFrame& frame,
                         const Eigen::Isometry3d& T_volume_camera, const IcpStatistics& tracking)
{
    double minRatio = kMinEigenvalueRatio;
    if (lastEigenvalueRatio_)
        minRatio = std::min(minRatio, kMinEigenvalueShare * *lastEigenvalueRatio_);
    return tracking.minEigenvalueRatio >= minRatio && accepts(volume, frame, T_volume_camera);
}

bool Relocalizer::isSuspicious(const IcpStatistics& tracking) const
{
    return usualQuality_ && (share(tracking.inliers, tracking.validPoints) <
                                 kMinInlierShare * usualQuality_->inlierRatio ||
                             tracking.rmse > kMaxRmseGrowth * usualQuality_->rmse);
}

bool Relocalizer::colorsContradict(const TsdfVolume& volume, std::span<const std::uint8_t> bgr,
                                   const Eigen::Isometry3d& T_volume_camera)
{
    const std::vector<float> depth = predictedDepths(raycaster_, volume, {T_volume_camera});
    const std::vector<float> colors = gpu::download<float>(queue_, raycaster_.colors(), 0, 3 * depth.size());
    // The model may agree with a small part of the frame only
    return contradicts(correlateColors(bgr, frameIntrinsics_, level_, measuredDepth(), depth, colors,
                                       Surroundings::Compared));
}

std::optional<Eigen::Isometry3d> Relocalizer::find(const TsdfVolume& volume, const QueryFrame& frame,
                                                   const std::optional<Eigen::Isometry3d>& T_volume_refused)
{
    const std::vector<float> measured = measuredDepth();
    const std::optional<Candidate> found = search(volume, measured, frame);
    if (!found)
        return std::nullopt;
    if (T_volume_refused && areDifferent(*T_volume_refused, found->T_volume_camera) &&
        !agreeingAmong({{*T_volume_refused, false}}, volume, measured, frame).empty())
        return std::nullopt;
    return found->T_volume_camera;
}

std::optional<Eigen::Isometry3d> Relocalizer::findBetter(const TsdfVolume& volume, const QueryFrame& frame,
                                                         const Eigen::Isometry3d& T_volume_camera)
{
    const std::vector<float> measured = measuredDepth();
    const DepthConsistency tracked = compareDepths(measured, predictedDepths(raycaster_, volume, {T_volume_camera}),
                                                   intrinsics_.width, intrinsics_.height);
    if (agrees(tracked, frame.afterFailure) || canBeAChange(tracked))
        return std::nullopt;
    const std::optional<Candidate> found = search(volume, measured, frame);
    if (!found || static_cast<double>(found->agreeing) < kMinGain * static_cast<double>(tracked.agreeing))
        return std::nullopt;
    return found->T_volume_camera;
}

std::optional<Relocalizer::Candidate> Relocalizer::search(const TsdfVolume& volume, const std::vector<float>& measured,
                                                          const QueryFrame& frame)
{
    const auto valid = std::ranges::count_if(measured, [](float z) { return !std::isnan(z); });
    if (share(valid, std::ssize(measured)) < kMinMeasured)
        return std::nullopt;
    if (views_.empty())
        renderViews(volume);
    // Computes the levels of current_ that are not shared
    preprocessing_.computeModel(current_);

    const std::vector<Candidate> candidates =
        agreeingAmong(alignFrom(volume, startsFor(measured)), volume, measured, frame);
    const Candidate* best = nullptr;
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        for (std::size_t j = i + 1; j < candidates.size(); ++j) {
            if (areDifferent(candidates[i].T_volume_camera, candidates[j].T_volume_camera))
                return std::nullopt;
        }
        if (candidates[i].determined && (!best || candidates[i].agreeing > best->agreeing))
            best = &candidates[i];
    }
    return best ? std::optional(*best) : std::nullopt;
}

bool Relocalizer::confirms(const TsdfVolume& volume, const QueryFrame& frame,
                           const Eigen::Isometry3d& T_volume_found, const IcpResult& tracked)
{
    return !areDifferent(tracked.T_prev_camera, Eigen::Isometry3d::Identity()) &&
           tracked.statistics.minEigenvalueRatio >= kMinEigenvalueRatio &&
           accepts(volume, frame, compose(T_volume_found, tracked.T_prev_camera));
}

void Relocalizer::renderViews(const TsdfVolume& volume)
{
    std::vector<Eigen::Isometry3d> poses = viewpoints_.poses();
    if (lastPose_) {
        constexpr double kTurn = kTurnDeg * std::numbers::pi / 180.;
        for (int yaw = -kTurns; yaw <= kTurns; ++yaw) {
            for (int pitch = -kTurns; pitch <= kTurns; ++pitch) {
                Eigen::Isometry3d turn = Eigen::Isometry3d::Identity();
                turn.rotate(Eigen::AngleAxisd(yaw * kTurn, Eigen::Vector3d::UnitY()));
                turn.rotate(Eigen::AngleAxisd(pitch * kTurn, Eigen::Vector3d::UnitX()));
                poses.push_back(compose(*lastPose_, turn));
            }
        }
    }
    const std::vector<float> depths = predictedDepths(viewRaycaster_, volume, poses);
    const std::size_t pixels = pixelCount(viewIntrinsics_);
    for (std::size_t i = 0; i < poses.size(); ++i) {
        const auto depth = depths.begin() + static_cast<std::ptrdiff_t>(i * pixels);
        views_.push_back({poses[i], {depth, depth + static_cast<std::ptrdiff_t>(pixels)}});
    }
}

std::vector<Eigen::Isometry3d> Relocalizer::startsFor(const std::vector<float>& measured) const
{
    // The sum of the differences. The number of measured depths, by which a mean would divide it, is the same
    // for all views.
    const auto difference = [&](const View& view) {
        double sum = 0.;
        std::size_t i = 0;
        for (int v = 0; v < viewIntrinsics_.height; ++v) {
            for (int u = 0; u < viewIntrinsics_.width; ++u, ++i) {
                // The pixel of the frame at the same place (see Intrinsics::level)
                const float z = measured[static_cast<std::size_t>(v << kViewLevel) *
                                             static_cast<std::size_t>(intrinsics_.width) +
                                         static_cast<std::size_t>(u << kViewLevel)];
                if (std::isnan(z))
                    continue;
                // The limit also if the depth of the view is NaN
                const float d = std::fabs(z - view.depth[i]);
                sum += double{d < kMaxDifference ? d : kMaxDifference};
            }
        }
        return sum;
    };
    std::vector<std::pair<double, std::size_t>> order;
    for (std::size_t i = 0; i < views_.size(); ++i)
        order.emplace_back(difference(views_[i]), i);
    std::ranges::sort(order);

    std::vector<Eigen::Isometry3d> starts;
    // Adds the most similar views that are farther than the distances from all starts until there are count
    const auto addUpTo = [&](std::size_t count, double distance, double distanceDeg) {
        for (const auto& [_, i] : order) {
            if (starts.size() == count)
                return;
            const Eigen::Isometry3d& pose = views_[i].T_volume_camera;
            const bool close = std::ranges::any_of(starts, [&](const Eigen::Isometry3d& start) {
                return isWithin(start, pose, distance, distanceDeg);
            });
            if (!close)
                starts.push_back(pose);
        }
    };
    addUpTo(kStarts, kMinStartDistance, kMinStartDistanceDeg);
    addUpTo(starts.size() + 1, kOtherPlace, kOtherPlaceDeg);
    return starts;
}

std::vector<Relocalizer::Candidate> Relocalizer::alignFrom(const TsdfVolume& volume,
                                                           const std::vector<Eigen::Isometry3d>& starts)
{
    std::vector<Alignment> alignments;
    for (const Eigen::Isometry3d& start : starts)
        alignments.push_back({start, {}});
    // The model is predicted again for each of them, so that at the end it shows what the camera sees from
    // where it is, without the occlusions of where the search started
    for (Icp* icp : {&wideIcp_, &narrowIcp_, &narrowIcp_})
        align(*icp, volume, alignments);
    std::vector<Candidate> settled;
    for (const Alignment& alignment : alignments) {
        if (isSettled(alignment.lastStep))
            settled.push_back({alignment.T_volume_camera,
                               alignment.lastStep.statistics.minEigenvalueRatio >= kMinEigenvalueRatio});
    }
    return settled;
}

void Relocalizer::align(Icp& icp, const TsdfVolume& volume, std::vector<Alignment>& alignments)
{
    if (alignments.empty())
        return;
    int count = 0;
    for (const Alignment& alignment : alignments)
        raycaster_.raycast(volume, alignment.T_volume_camera, count++);
    preprocessing_.computeModel(model_, count);
    const std::vector<IcpResult> steps = icp.trackAll(current_, model_, count, Eigen::Isometry3d::Identity());
    for (std::size_t i = 0; i < steps.size(); ++i)
        alignments[i] = {compose(alignments[i].T_volume_camera, steps[i].T_prev_camera), steps[i]};
    std::erase_if(alignments, [](const Alignment& a) { return a.lastStep.status != TrackingStatus::Ok; });
}

bool Relocalizer::accepts(const TsdfVolume& volume, const QueryFrame& frame,
                          const Eigen::Isometry3d& T_volume_camera)
{
    const std::vector<Candidate> agreeing =
        agreeingAmong({{T_volume_camera, true}}, volume, measuredDepth(), frame);
    return !agreeing.empty() && agreeing.front().determined;
}

std::vector<Relocalizer::Candidate> Relocalizer::agreeingAmong(const std::vector<Candidate>& candidates,
                                                               const TsdfVolume& volume,
                                                               const std::vector<float>& measured,
                                                               const QueryFrame& frame)
{
    std::vector<Eigen::Isometry3d> poses;
    for (const Candidate& candidate : candidates)
        poses.push_back(candidate.T_volume_camera);
    const std::size_t pixels = measured.size();
    const std::vector<float> depths = predictedDepths(raycaster_, volume, poses);
    std::vector<float> colors; // of the same predictions, read once a depth agrees: in most lost frames none does
    std::vector<Candidate> agreeing;
    for (std::size_t i = 0; i < poses.size(); ++i) {
        const auto depth = std::span(depths).subspan(i * pixels, pixels);
        const DepthConsistency consistency = compareDepths(measured, depth, intrinsics_.width, intrinsics_.height);
        if (!agrees(consistency, frame.afterFailure))
            continue;
        if (colors.empty())
            colors = gpu::download<float>(queue_, raycaster_.colors(), 0, 3 * depths.size());
        const std::optional<double> correlation =
            correlateColors(frame.bgr, frameIntrinsics_, level_, measured, depth,
                            std::span(colors).subspan(3 * i * pixels, 3 * pixels));
        if (!contradicts(correlation))
            agreeing.push_back({poses[i], candidates[i].determined && determinesPose(static_cast<int>(i)),
                                consistency.agreeing});
    }
    return agreeing;
}

bool Relocalizer::determinesPose(int image) const
{
    const VertexNormalPyramid::Level& level = current_.level(0);
    const std::size_t values = 3 * pixelCount(intrinsics_);
    const std::size_t first = static_cast<std::size_t>(image) * values;
    const std::vector<std::vector<float>> maps = gpu::downloadParts<float>(
        queue_,
        {{level.vertices, 0}, {level.normals, 0}, {raycaster_.vertices(), first}, {raycaster_.normals(), first}},
        values);
    return leastVisibleMotion(maps[0], maps[1], maps[2], maps[3]) >= kMinVisibleMotion;
}

std::vector<float> Relocalizer::predictedDepths(Raycaster& raycaster, const TsdfVolume& volume,
                                                const std::vector<Eigen::Isometry3d>& poses)
{
    if (poses.empty())
        return {};
    int count = 0;
    for (const Eigen::Isometry3d& pose : poses)
        raycaster.raycast(volume, pose, count++);
    return gpu::download<float>(queue_, raycaster.depth(), 0, poses.size() * pixelCount(raycaster.intrinsics()));
}

std::vector<float> Relocalizer::measuredDepth() const
{
    // The z components, the last third of the planar map
    const std::size_t pixels = pixelCount(intrinsics_);
    return gpu::download<float>(queue_, current_.level(0).vertices, 2 * pixels, pixels);
}

} // namespace kinfu
