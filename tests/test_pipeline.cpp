// Tests of the pipeline: the reconstruction of an analytic scene, the placement of the volume, the
// tracking of the camera and the frames that it fuses.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numbers>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>

#include "kinfu/gpu/buffer.hpp"
#include "kinfu/pipeline.hpp"
#include "kinfu/pose.hpp"
#include "planar_image.hpp"
#include "synthetic_scene.hpp"
#include "test_common.hpp"

namespace kinfu::test {

using app::interleave;

namespace {

constexpr float kDepthScale = 5000.f;

Intrinsics intrinsicsOf(const synthetic::Intrinsics& camera)
{
    return {camera.fx, camera.fy, camera.cx, camera.cy, camera.width, camera.height};
}

Eigen::Isometry3d isometry(const Eigen::Matrix4f& pose)
{
    return Eigen::Isometry3d(pose.cast<double>());
}

// A frame as a sensor delivers it, 16-bit depth in units of 1 / depthScale m and 8-bit colors
struct SensorFrame {
    cv::Mat depth; // CV_16UC1
    cv::Mat bgr;   // CV_8UC3, empty without colors
    float depthScale = kDepthScale;

    [[nodiscard]] DepthFrameView view() const
    {
        const std::span<const std::uint16_t> rawDepth(depth.ptr<std::uint16_t>(), depth.total());
        std::span<const std::uint8_t> colors;
        if (!bgr.empty())
            colors = {bgr.ptr<std::uint8_t>(), 3 * bgr.total()};
        return {rawDepth, depthScale, colors, depth.cols, depth.rows};
    }
};

SensorFrame sensorFrame(const synthetic::Rendering& rendering)
{
    cv::Mat depth = rendering.depth.clone();
    cv::patchNaNs(depth, 0.);
    SensorFrame frame;
    depth.convertTo(frame.depth, CV_16U, kDepthScale);
    rendering.color.convertTo(frame.bgr, CV_8U, 255.);
    return frame;
}

// The scene of synthetic_scene.hpp, seen by a downscaled Kinect, and a volume around it
struct SceneFixture {
    synthetic::Scene scene = synthetic::defaultScene();
    synthetic::Intrinsics camera = synthetic::Intrinsics::tum().scaled(4);
    Intrinsics intrinsics = intrinsicsOf(camera);
    Settings settings{.volume = {128, 2.f, 0.05f, 0.05f, 64.f}, .depthRange = {.max = 5.f}};

    [[nodiscard]] float voxelSize() const
    {
        return settings.volume.size / static_cast<float>(settings.volume.resolution);
    }

    [[nodiscard]] SensorFrame frame(const Eigen::Matrix4f& T_volume_camera) const
    {
        return sensorFrame(synthetic::render(scene, camera, T_volume_camera));
    }

    // True if the surface seen at pixel (u, v) at depth d lies well inside the volume
    [[nodiscard]] bool insideVolume(const Eigen::Matrix4f& T_volume_camera, int u, int v, float d) const
    {
        const Eigen::Vector3f pCam(d * (static_cast<float>(u) - camera.cx) / camera.fx,
                                   d * (static_cast<float>(v) - camera.cy) / camera.fy, d);
        const Eigen::Vector3f p = T_volume_camera.topLeftCorner<3, 3>() * pCam + T_volume_camera.topRightCorner<3, 1>();
        const float limit = settings.volume.size / 2 - 4 * voxelSize();
        return std::fabs(p.x()) < limit && std::fabs(p.y()) < limit && std::fabs(p.z()) < limit;
    }
};

struct Comparison {
    float coverage;
    float medianError;
    float p95Error;
    float normalAgreement;
    float medianColorError;
};

// Compares the surface predicted from the pose T_volume_camera with the analytic rendering
Comparison compareWithGroundTruth(const SceneFixture& f, const Eigen::Matrix4f& T_volume_camera,
                                  const SurfaceMaps& prediction)
{
    const synthetic::Rendering truth = synthetic::render(f.scene, f.camera, T_volume_camera);
    const std::vector<float> predictedDepth = gpu::download<float>(testQueue(), prediction.depth);
    const std::vector<float> rn = gpu::download<float>(testQueue(), prediction.normals);
    cv::Mat predictedColor(f.camera.height, f.camera.width, CV_32FC3);
    interleave(predictedColor, gpu::download<float>(testQueue(), prediction.colors));

    // Color edges are blurred by trilinear interpolation, so only compare pixels away from them
    cv::Mat gray, edges;
    cv::cvtColor(truth.color, gray, cv::COLOR_BGR2GRAY);
    gray.convertTo(gray, CV_8U, 255.0);
    cv::Canny(gray, edges, 10, 30);
    cv::dilate(edges, edges, cv::Mat(), cv::Point(-1, -1), 2);

    const std::size_t n = predictedDepth.size();
    std::vector<float> depthErrors, colorErrors;
    int expected = 0, normalsCompared = 0, normalsAgree = 0;
    for (int v = 0; v < f.camera.height; ++v) {
        for (int u = 0; u < f.camera.width; ++u) {
            const float d = truth.depth.at<float>(v, u);
            if (std::isnan(d) || !f.insideVolume(T_volume_camera, u, v, d))
                continue;
            ++expected;
            const std::size_t i = static_cast<std::size_t>(u) + static_cast<std::size_t>(f.camera.width) * v;
            const float r = predictedDepth[i];
            if (std::isnan(r))
                continue;
            depthErrors.push_back(std::fabs(r - d));

            // With the analytic normal, both point away from the camera
            const cv::Vec3f tn = truth.normals.at<cv::Vec3f>(v, u);
            const float dot = rn[i] * tn[0] + rn[i + n] * tn[1] + rn[i + 2 * n] * tn[2];
            if (!std::isnan(dot)) {
                ++normalsCompared;
                if (dot > 0.9f)
                    ++normalsAgree;
            }

            if (!edges.at<std::uint8_t>(v, u)) {
                const cv::Vec3f diff = predictedColor.at<cv::Vec3f>(v, u) - truth.color.at<cv::Vec3f>(v, u);
                colorErrors.push_back(std::max({std::fabs(diff[0]), std::fabs(diff[1]), std::fabs(diff[2])}));
            }
        }
    }
    Comparison c;
    c.coverage = expected > 0 ? static_cast<float>(depthErrors.size()) / static_cast<float>(expected) : 0.f;
    c.medianError = percentile(depthErrors, 0.5f);
    c.p95Error = percentile(depthErrors, 0.95f);
    c.normalAgreement =
        normalsCompared > 0 ? static_cast<float>(normalsAgree) / static_cast<float>(normalsCompared) : 0.f;
    c.medianColorError = percentile(colorErrors, 0.5f);
    return c;
}

void expectMatchesGroundTruth(const SceneFixture& f, const Comparison& c)
{
    SCOPED_TRACE(::testing::Message() << "coverage " << c.coverage << ", median error " << c.medianError
                                      << ", p95 error " << c.p95Error << ", normal agreement " << c.normalAgreement
                                      << ", median color error " << c.medianColorError);
    EXPECT_GT(c.coverage, 0.97f);
    EXPECT_LT(c.medianError, 0.25f * f.voxelSize());
    EXPECT_LT(c.p95Error, 1.0f * f.voxelSize());
    EXPECT_GT(c.normalAgreement, 0.9f);
    EXPECT_LT(c.medianColorError, 0.02f);
}

// Floats that are equal or both NaN
bool sameValues(const std::vector<float>& a, const std::vector<float>& b)
{
    return std::equal(a.begin(), a.end(), b.begin(), b.end(),
                      [](float x, float y) { return x == y || (std::isnan(x) && std::isnan(y)); });
}

// A wall parallel to the image plane at distance metres, seen in the columns firstColumn.. of a camera
// of width x height pixels, without colors
SensorFrame wall(int width, int height, int firstColumn, float distance)
{
    SensorFrame frame{cv::Mat(height, width, CV_16UC1, cv::Scalar(0)), cv::Mat()};
    frame.depth.colRange(firstColumn, width) = cv::Scalar(distance * kDepthScale);
    return frame;
}

} // namespace

TEST(Pipeline, GroundTruthPosesReconstructTheScene)
{
    const SceneFixture f;
    Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
    const std::vector<Eigen::Matrix4f> poses = synthetic::trajectory(6);
    for (const Eigen::Matrix4f& pose : poses)
        EXPECT_TRUE(pipeline.processFrame(f.frame(pose).view(), isometry(pose)).fused);

    // The model that the pipeline predicted from the last pose, and the model predicted from a pose that
    // was never observed
    expectMatchesGroundTruth(f, compareWithGroundTruth(f, poses.back(), pipeline.model()));
    const Eigen::Matrix4f novel = synthetic::makePose(1.f, 0.5f, Eigen::Vector3f(0.015f, -0.01f, -1.0f));
    Raycaster raycaster = makeRaycaster(f.intrinsics);
    raycaster.raycast(pipeline.volume(), isometry(novel));
    const SurfaceMaps novelPrediction{raycaster.depth(), raycaster.vertices(), raycaster.normals(), raycaster.colors()};
    expectMatchesGroundTruth(f, compareWithGroundTruth(f, novel, novelPrediction));
}

TEST(Pipeline, FusesEveryFrameWithAPose)
{
    const SceneFixture f;
    Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
    std::vector<float> previousWeights = gpu::download<float>(testQueue(), pipeline.volume().weights());
    // The measured surface of a frame, from the depth that the pipeline fuses
    Preprocessing preprocessing = makePreprocessing(f.intrinsics);
    VertexNormalPyramid measured(testContext(), f.intrinsics);
    cl::Buffer pipelineVertices; // that measurement() returned for the frame before, with these values:
    std::vector<float> previousVertices;
    EXPECT_EQ(pipeline.placement(), VolumePlacement::None);
    for (const Eigen::Matrix4f& pose : synthetic::trajectory(3)) {
        const FrameResult result = pipeline.processFrame(f.frame(pose).view(), isometry(pose));
        EXPECT_TRUE(result.fused);
        // The caller chose the frame of the volume
        EXPECT_EQ(pipeline.placement(), VolumePlacement::Confirmed);
        EXPECT_EQ(result.status, TrackingStatus::Ok);
        EXPECT_EQ(result.T_volume_camera.matrix(), isometry(pose).matrix());
        EXPECT_FALSE(result.icp.has_value()) << "a frame with a pose is not tracked";
        EXPECT_GT(result.timings.preprocessing, 0.);
        EXPECT_EQ(result.timings.modelPyramid, 0.);
        EXPECT_EQ(result.timings.icp, 0.);
        EXPECT_GT(result.timings.integration, 0.);
        EXPECT_GT(result.timings.raycast, 0.);

        const std::vector<float> weights = gpu::download<float>(testQueue(), pipeline.volume().weights());
        EXPECT_TRUE(weights != previousWeights) << "the frame was not fused";
        previousWeights = weights;

        // Nothing needs the pyramid of the frame before measurement() is called, so it is not computed: the
        // buffer, which the pipeline uses for every frame, still has the vertices of the frame before
        if (!previousVertices.empty()) {
            EXPECT_TRUE(sameValues(gpu::download<float>(testQueue(), pipelineVertices), previousVertices));
        }

        // The measurement is level 0 of the pyramid of the frame, not the model predicted at its pose
        const VertexNormalPyramid::Level& measurement = pipeline.measurement();
        preprocessing.computeCurrent(pipeline.frame().depth(), measured);
        const std::vector<float> vertices = gpu::download<float>(testQueue(), measurement.vertices);
        EXPECT_TRUE(sameValues(vertices, gpu::download<float>(testQueue(), measured.level(0).vertices)));
        EXPECT_TRUE(sameValues(gpu::download<float>(testQueue(), measurement.normals),
                               gpu::download<float>(testQueue(), measured.level(0).normals)));
        EXPECT_FALSE(sameValues(vertices, gpu::download<float>(testQueue(), pipeline.model().vertices)));
        EXPECT_FALSE(sameValues(vertices, previousVertices));
        pipelineVertices = measurement.vertices;
        previousVertices = vertices;
    }
}

TEST(Pipeline, RejectsPosesThatAreNotRigidTransformationsWithoutChangingTheModel)
{
    // A pose that is not finite left the volume unchanged but counted as fused, and the kernels
    // transform with the pose and its inverse, which Isometry3d computes with the transposed rotation
    const SceneFixture f;
    const std::vector<Eigen::Matrix4f> poses = synthetic::trajectory(2);
    const SensorFrame frame = f.frame(poses[1]);
    std::vector<Eigen::Isometry3d> invalidPoses(6, isometry(poses[1]));
    invalidPoses[0].translation().x() = std::nan("");
    invalidPoses[1].translation().z() = std::numeric_limits<double>::infinity();
    invalidPoses[2].linear()(1, 2) = std::nan("");
    invalidPoses[3].linear().setZero();
    invalidPoses[4].linear() *= 1.01;
    invalidPoses[5].linear().col(2) *= -1.; // a reflection

    // The first frame: the volume stays empty, and the next frame without a pose places it
    Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
    for (const Eigen::Isometry3d& pose : invalidPoses)
        EXPECT_THROW((void)pipeline.processFrame(frame.view(), pose), std::invalid_argument) << pose.matrix();
    const std::vector<float> weights = gpu::download<float>(testQueue(), pipeline.volume().weights());
    EXPECT_TRUE(std::ranges::all_of(weights, [](float w) { return w == 0.f; }));
    EXPECT_TRUE(pipeline.processFrame(f.frame(poses[0]).view()).fused);

    // A later frame
    const auto state = [&pipeline] {
        return std::vector<std::vector<float>>{gpu::download<float>(testQueue(), pipeline.volume().values()),
                                               gpu::download<float>(testQueue(), pipeline.volume().weights()),
                                               gpu::download<float>(testQueue(), pipeline.volume().colors()),
                                               gpu::download<float>(testQueue(), pipeline.model().depth),
                                               gpu::download<float>(testQueue(), pipeline.frame().depth())};
    };
    const std::vector<std::vector<float>> before = state();
    for (const Eigen::Isometry3d& pose : invalidPoses) {
        EXPECT_THROW((void)pipeline.processFrame(frame.view(), pose), std::invalid_argument) << pose.matrix();
        const std::vector<std::vector<float>> after = state();
        for (std::size_t i = 0; i < before.size(); ++i)
            EXPECT_TRUE(sameValues(after[i], before[i])) << "buffer " << i << " changed, pose\n"
                                                         << pose.matrix();
    }
}

TEST(Pipeline, FirstFrameWithoutAPoseCentresTheVolumeOnItsSurface)
{
    // A wall at 1.5 m in the right half of the image: the valid vertices are centred on its middle
    const Intrinsics intrinsics{50.f, 40.f, 19.5f, 14.5f, 40, 30};
    const float distance = 1.5f;
    Pipeline pipeline = makePipeline(intrinsics, Settings{.volume = {.resolution = 32}});
    const FrameResult result = pipeline.processFrame(wall(40, 30, 20, distance).view());

    EXPECT_TRUE(result.fused);
    EXPECT_EQ(result.T_volume_camera.linear(), Eigen::Matrix3d::Identity());
    const double meanColumn = (20 + 39) / 2.;
    const double meanRow = (0 + 29) / 2.;
    const Eigen::Vector3d centroid(distance * (meanColumn - intrinsics.cx) / intrinsics.fx,
                                   distance * (meanRow - intrinsics.cy) / intrinsics.fy, distance);
    EXPECT_LT((result.T_volume_camera.translation() + centroid).norm(), 1e-6)
        << result.T_volume_camera.translation().transpose();
}

// The model predicted from a frame with fewer valid depths than the ICP needs on level 0 could not
// be tracked against: such a frame does not place the volume, and the next one tries again.
TEST(Pipeline, FirstFrameWithTooFewValidDepthsDoesNotPlaceTheVolume)
{
    const Intrinsics intrinsics{50.f, 40.f, 19.5f, 14.5f, 40, 30};
    Pipeline pipeline = makePipeline(intrinsics, Settings{.volume = {.resolution = 32}});
    // No valid depth, then 60, fewer than the 64 of IcpSolverSettings::minInliers
    ASSERT_EQ(IcpSolverSettings{}.minInliers, 64);
    for (const int firstColumn : {40, 38}) {
        const FrameResult result = pipeline.processFrame(wall(40, 30, firstColumn, 1.f).view());
        EXPECT_FALSE(result.fused) << firstColumn;
        EXPECT_EQ(result.status, TrackingStatus::NotEnoughCorrespondences) << nameOf(result.status);
        EXPECT_EQ(result.T_volume_camera.matrix(), Eigen::Matrix4d::Identity());
        EXPECT_FALSE(result.icp.has_value());
        EXPECT_GT(result.timings.preprocessing, 0.);
        EXPECT_EQ(result.timings.integration, 0.);
        const std::vector<float> weights = gpu::download<float>(testQueue(), pipeline.volume().weights());
        EXPECT_TRUE(std::ranges::all_of(weights, [](float w) { return w == 0.f; })) << firstColumn;
        EXPECT_EQ(pipeline.placement(), VolumePlacement::None);
    }
    // 90 valid depths
    const FrameResult placed = pipeline.processFrame(wall(40, 30, 37, 1.f).view());
    EXPECT_TRUE(placed.fused);
    EXPECT_EQ(placed.status, TrackingStatus::Ok);
    EXPECT_FALSE(placed.icp.has_value());
    EXPECT_EQ(pipeline.placement(), VolumePlacement::Provisional);
}

// At 160 x 120 pixels the share IcpSolverSettings::minInlierFraction of the pixels, 192, is more than
// minInliers and decides: 191 valid depths do not place the volume, 192 do. The pixels of the frame
// count, not those of a coarser level of the pyramid.
TEST(Pipeline, FirstFrameNeedsAShareOfItsPixelsAsValidDepths)
{
    const Intrinsics intrinsics = intrinsicsOf(synthetic::Intrinsics::tum().scaled(4));
    ASSERT_EQ(intrinsics.width * intrinsics.height, 19200);
    ASSERT_EQ(IcpSolverSettings{}.minInlierFraction, 0.01);
    // A wall at 1 m in the first validDepths pixels in row-major order
    const auto frame = [&intrinsics](int validDepths) {
        SensorFrame first{cv::Mat(intrinsics.height, intrinsics.width, CV_16UC1, cv::Scalar(0)), cv::Mat()};
        first.depth.reshape(1, 1).colRange(0, validDepths) = cv::Scalar(kDepthScale);
        return first;
    };
    Pipeline pipeline = makePipeline(intrinsics, Settings{.volume = {.resolution = 32}});
    const FrameResult tooFew = pipeline.processFrame(frame(191).view());
    EXPECT_FALSE(tooFew.fused);
    EXPECT_EQ(tooFew.status, TrackingStatus::NotEnoughCorrespondences) << nameOf(tooFew.status);
    EXPECT_TRUE(pipeline.processFrame(frame(192).view()).fused);
}

TEST(Pipeline, RejectsFramesOfAnotherSize)
{
    const Intrinsics intrinsics{50.f, 40.f, 19.5f, 14.5f, 40, 30};
    Pipeline pipeline = makePipeline(intrinsics, Settings{.volume = {.resolution = 32}});
    EXPECT_THROW((void)pipeline.processFrame(wall(30, 40, 10, 1.f).view()), std::invalid_argument);
}

TEST(Pipeline, RejectsInvalidSettings)
{
    const Intrinsics intrinsics{50.f, 40.f, 19.5f, 14.5f, 40, 30};
    EXPECT_THROW(makePipeline(intrinsics, Settings{.volume = {.resolution = 0}}), std::invalid_argument);
    EXPECT_THROW(makePipeline(intrinsics, Settings{.depthRange = {.max = 0.f}}), std::invalid_argument);
    EXPECT_THROW(makePipeline(intrinsics, Settings{.volume = {.resolution = 32}, .icp = {.maxDistance = 0.f}}),
                 std::invalid_argument);
    EXPECT_THROW(makePipeline(intrinsics, Settings{.volume = {.resolution = 32},
                                                   .icp = {.solver = {.degeneracyThreshold = 1.}}}),
                 std::invalid_argument);
    EXPECT_THROW(makePipeline({0.f, 40.f, 19.5f, 14.5f, 40, 30}, Settings{}), std::invalid_argument);
    // Level 2 of the pyramid would have no pixels
    EXPECT_THROW(makePipeline({50.f, 40.f, 1.5f, 1.5f, 3, 4}, Settings{.volume = {.resolution = 32}}),
                 std::invalid_argument);
    // Rejected before any buffer is allocated: the raycast of a frame could take seconds
    EXPECT_THROW(makePipeline({2000.f, 2000.f, 1919.5f, 1079.5f, 3840, 2160}, Settings{.volume = {.resolution = 298}}),
                 std::invalid_argument);
}

namespace {

// The errors of an estimated camera pose
struct PoseError {
    double position;    // [m]
    double rotationDeg; // angle of the rotation between estimate and truth
};

PoseError poseError(const Eigen::Isometry3d& estimate, const Eigen::Matrix4f& truth)
{
    const Eigen::Isometry3d t = isometry(truth);
    return {(estimate.translation() - t.translation()).norm(),
            Eigen::AngleAxisd(t.linear().transpose() * estimate.linear()).angle() * 180. / std::numbers::pi};
}

// The camera of the first pose of synthetic::trajectory, 1 m in front of the large sphere, moved
// by x metres along its x axis
Eigen::Matrix4f sideways(float x)
{
    return synthetic::makePose(0.f, 0.f, Eigen::Vector3f(x, 0.f, -1.f));
}

// A frame with the depth noise of the sensor model, deterministic for a given seed
SensorFrame noisyFrame(const SceneFixture& f, const Eigen::Matrix4f& T_volume_camera, std::uint32_t seed)
{
    synthetic::Rendering rendering = synthetic::render(f.scene, f.camera, T_volume_camera);
    rendering.depth = synthetic::withSensorNoise(rendering.depth, seed);
    return sensorFrame(rendering);
}

// A frame without any valid depth
SensorFrame emptyFrame(const SceneFixture& f)
{
    return {cv::Mat(f.camera.height, f.camera.width, CV_16UC1, cv::Scalar(0)), cv::Mat()};
}

// A frame of the camera at T_volume_camera whose valid depths fill only a centred square of side x
// side pixels
SensorFrame windowFrame(const SceneFixture& f, const Eigen::Matrix4f& T_volume_camera, int side)
{
    SensorFrame frame = f.frame(T_volume_camera);
    const cv::Rect window((f.camera.width - side) / 2, (f.camera.height - side) / 2, side, side);
    cv::Mat depth(frame.depth.size(), CV_16UC1, cv::Scalar(0));
    frame.depth(window).copyTo(depth(window));
    frame.depth = depth;
    return frame;
}

// Whether every voxel of the volume is unobserved, as in a new volume
bool isEmpty(const TsdfVolume& volume)
{
    return std::ranges::all_of(gpu::download<float>(testQueue(), volume.values()),
                               [](float v) { return std::isnan(v); }) &&
           std::ranges::all_of(gpu::download<float>(testQueue(), volume.weights()), [](float w) { return w == 0.f; }) &&
           std::ranges::all_of(gpu::download<float>(testQueue(), volume.colors()), [](float c) { return c == 0.f; });
}

// The volume and the model prediction of a pipeline
std::vector<std::vector<float>> stateOf(const Pipeline& pipeline)
{
    const TsdfVolume& volume = pipeline.volume();
    const SurfaceMaps model = pipeline.model();
    std::vector<std::vector<float>> state;
    for (const cl::Buffer& buffer :
         {volume.values(), volume.weights(), volume.colors(), model.depth, model.vertices, model.normals, model.colors})
        state.push_back(gpu::download<float>(testQueue(), buffer));
    return state;
}

// Whether two trackings had the same outcome, to the last bit
bool sameStatistics(const IcpStatistics& a, const IcpStatistics& b)
{
    return a.iterations == b.iterations && a.inliers == b.inliers && a.validPoints == b.validPoints &&
           a.rmse == b.rmse && a.minEigenvalueRatio == b.minEigenvalueRatio &&
           a.constrainedDirections == b.constrainedDirections && a.converged == b.converged;
}

// Whether two pipelines processed a frame alike, to the last bit: the pipelines are deterministic,
// so the tracking of the same frame against the same model differs only by its initial guess
bool sameResult(const FrameResult& a, const FrameResult& b)
{
    return a.T_volume_camera.matrix() == b.T_volume_camera.matrix() && a.fused == b.fused && a.status == b.status &&
           a.icp.has_value() == b.icp.has_value() && (!a.icp || sameStatistics(*a.icp, *b.icp));
}

// A frame of a sequence and what the pipeline makes of it
struct SequenceFrame {
    const char* name;
    SensorFrame frame;
    std::optional<Eigen::Isometry3d> T_volume_camera; // the given pose, if any
    bool fused;
    VolumePlacement placement; // after the frame
};

// The measurement and the tracking of the pipeline by components of its own, with new pyramids for every
// frame, so that nothing of an earlier frame can be in them
class PyramidReference {
public:
    explicit PyramidReference(const SceneFixture& f)
        : intrinsics_(f.intrinsics),
          input_(makeInputFrame(f.intrinsics, f.settings.depthRange)),
          preprocessing_(makePreprocessing(f.intrinsics)),
          icp_(testContext(), testQueue(), openclEnvironment().programs.icp, f.intrinsics, f.settings.icp)
    {
    }

    VertexNormalPyramid measure(const SensorFrame& frame)
    {
        input_.upload(frame.view());
        VertexNormalPyramid current(testContext(), intrinsics_);
        preprocessing_.computeCurrent(input_.depth(), current);
        return current;
    }

    // Tracks a measured frame against a model prediction, from no motion
    IcpResult track(const VertexNormalPyramid& current, const SurfaceMaps& prediction)
    {
        VertexNormalPyramid model(testContext(), intrinsics_, prediction.vertices, prediction.normals);
        preprocessing_.computeModel(model);
        return icp_.track(current, model, Eigen::Isometry3d::Identity());
    }

private:
    Intrinsics intrinsics_;
    InputFrame input_;
    Preprocessing preprocessing_;
    Icp icp_;
};

} // namespace

// The pipeline computes the pyramids of the frame and of the model only for the frames that it tracks,
// and that of another frame when its measurement is read. Whatever came before a frame (frames with a
// given pose, tracked frames, failures, a discarded placement), and whether the measurements are read or
// not, it is tracked with its own pyramid against that of the current model prediction, and its
// measurement is its own, bit for bit like those of the reference.
TEST(Pipeline, TracksWithThePyramidsOfTheFrameAndOfTheLastModelInEveryOrder)
{
    const SceneFixture f;
    const std::vector<Eigen::Matrix4f> poses = synthetic::trajectory(9);
    const auto given = [&](const char* name, std::size_t i) {
        return SequenceFrame{name, f.frame(poses[i]), isometry(poses[i]), true, VolumePlacement::Confirmed};
    };
    const auto tracked = [&](const char* name, std::size_t i) {
        return SequenceFrame{name, f.frame(poses[i]), {}, true, VolumePlacement::Confirmed};
    };
    const auto failing = [&](const char* name) {
        return SequenceFrame{name, emptyFrame(f), {}, false, VolumePlacement::Confirmed};
    };
    // The complete frame fails before any frame has been tracked against the window of the first.
    const SequenceFrame placing{"placing", windowFrame(f, poses[0], 28), {}, true, VolumePlacement::Provisional};
    const SequenceFrame discarding{"discarding", f.frame(poses[1]), {}, false, VolumePlacement::None};
    const SequenceFrame placingAgain{"placing again", f.frame(poses[2]), {}, true, VolumePlacement::Provisional};
    const SequenceFrame notPlacing{"too few depths to place", emptyFrame(f), {}, false, VolumePlacement::None};
    const std::vector<std::vector<SequenceFrame>> sequences{
        {given("given", 0), tracked("tracked after given", 1), given("given after tracked", 2),
         tracked("tracked after given again", 3), failing("failing after tracked"),
         tracked("tracked after a failure", 4), given("given after tracked again", 5), failing("failing after given"),
         given("given after a failure", 6), tracked("tracked after a failure and a given pose", 7),
         tracked("tracked after tracked", 8)},
        {notPlacing, placing, discarding, placingAgain, tracked("tracked after the discarded placement", 3)},
        {placing, discarding, notPlacing, given("given after the discarded placement", 2),
         tracked("tracked after the discarded placement and a given pose", 3)}};
    PyramidReference reference(f);
    const auto run = [&](const std::vector<SequenceFrame>& sequence, bool readMeasurements) {
        Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
        Eigen::Isometry3d T_volume_model = Eigen::Isometry3d::Identity(); // of the last fused frame
        for (const SequenceFrame& next : sequence) {
            SCOPED_TRACE(next.name);
            const VertexNormalPyramid measured = reference.measure(next.frame);
            std::optional<IcpResult> expected;
            if (!next.T_volume_camera && pipeline.placement() != VolumePlacement::None)
                expected = reference.track(measured, pipeline.model());

            const FrameResult result = pipeline.processFrame(next.frame.view(), next.T_volume_camera);
            ASSERT_EQ(result.fused, next.fused) << nameOf(result.status);
            ASSERT_EQ(pipeline.placement(), next.placement);
            ASSERT_EQ(result.icp.has_value(), expected.has_value());
            if (expected) {
                EXPECT_EQ(result.status, expected->status) << nameOf(result.status);
                EXPECT_TRUE(sameStatistics(*result.icp, expected->statistics));
                if (result.fused) {
                    EXPECT_EQ(result.T_volume_camera.matrix(),
                              compose(T_volume_model, expected->T_prev_camera).matrix());
                }
            }
            if (result.fused)
                T_volume_model = result.T_volume_camera;

            if (readMeasurements) {
                const VertexNormalPyramid::Level& measurement = pipeline.measurement();
                EXPECT_TRUE(sameValues(gpu::download<float>(testQueue(), measurement.vertices),
                                       gpu::download<float>(testQueue(), measured.level(0).vertices)));
                EXPECT_TRUE(sameValues(gpu::download<float>(testQueue(), measurement.normals),
                                       gpu::download<float>(testQueue(), measured.level(0).normals)));
            }
        }
    };
    for (const bool readMeasurements : {false, true}) {
        SCOPED_TRACE(readMeasurements ? "with the measurements" : "without the measurements");
        for (const std::vector<SequenceFrame>& sequence : sequences)
            run(sequence, readMeasurements);
    }
}

// The first frame is given its pose, so that the volume and the estimated poses are in the frame of
// the scene; every later frame is tracked. Measured on PoCL: ATE (RMSE of the position errors) 0.23
// mm, at most 0.35 mm and 0.30 deg. The scene is nearly symmetric about the optical axis of the
// first camera, the axis of the large sphere and the normal of the plane: only the small sphere
// constrains the rotation about it, and every rotation error above 0.1 deg is about the optical
// axis of the frame. The bounds are about three times the measured errors.
TEST(Pipeline, TracksTheCameraAlongANoisyTrajectory)
{
    const SceneFixture f{.camera = synthetic::Intrinsics::tum().scaled(2)};
    const std::vector<Eigen::Matrix4f> poses = synthetic::trajectory(21);
    Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
    double squaredErrors = 0.;
    PoseError largest{0., 0.};
    for (std::size_t i = 0; i < poses.size(); ++i) {
        const SensorFrame frame = noisyFrame(f, poses[i], static_cast<std::uint32_t>(100 + i));
        const FrameResult result = i == 0 ? pipeline.processFrame(frame.view(), isometry(poses[i]))
                                          : pipeline.processFrame(frame.view());
        ASSERT_TRUE(result.fused) << "frame " << i << ": " << nameOf(result.status);
        EXPECT_EQ(result.icp.has_value(), i > 0) << "frame " << i;
        const PoseError error = poseError(result.T_volume_camera, poses[i]);
        squaredErrors += error.position * error.position;
        largest = {std::max(largest.position, error.position), std::max(largest.rotationDeg, error.rotationDeg)};
    }
    const double ate = std::sqrt(squaredErrors / static_cast<double>(poses.size()));
    std::cout << "ATE " << ate * 1e3 << " mm, largest errors " << largest.position * 1e3 << " mm and "
              << largest.rotationDeg << " deg\n";
    EXPECT_LT(ate, 0.7e-3);
    EXPECT_LT(largest.position, 1e-3);
    EXPECT_LT(largest.rotationDeg, 0.9);
}

// A frame whose tracking fails is not fused: the volume, the pose and the model prediction of the
// last fused frame stay, and the next frame is tracked against that prediction.
TEST(Pipeline, DoesNotFuseAFrameWhoseTrackingFails)
{
    const SceneFixture f;
    const std::vector<Eigen::Matrix4f> poses = synthetic::trajectory(4);
    Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
    (void)pipeline.processFrame(f.frame(poses[0]).view(), isometry(poses[0]));
    const FrameResult tracked = pipeline.processFrame(f.frame(poses[1]).view());
    ASSERT_TRUE(tracked.fused);
    const std::vector<std::vector<float>> before = stateOf(pipeline);

    const FrameResult failed = pipeline.processFrame(emptyFrame(f).view());
    EXPECT_FALSE(failed.fused);
    EXPECT_EQ(failed.status, TrackingStatus::NotEnoughCorrespondences) << nameOf(failed.status);
    EXPECT_EQ(failed.T_volume_camera.matrix(), tracked.T_volume_camera.matrix());
    EXPECT_EQ(pipeline.placement(), VolumePlacement::Confirmed);
    ASSERT_TRUE(failed.icp.has_value());
    EXPECT_EQ(failed.icp->inliers, 0);
    EXPECT_GT(failed.timings.preprocessing, 0.);
    EXPECT_GT(failed.timings.modelPyramid, 0.);
    EXPECT_GT(failed.timings.icp, 0.);
    EXPECT_EQ(failed.timings.integration, 0.);
    EXPECT_EQ(failed.timings.raycast, 0.);
    const std::vector<std::vector<float>> after = stateOf(pipeline);
    for (std::size_t i = 0; i < before.size(); ++i)
        EXPECT_TRUE(sameValues(after[i], before[i])) << "buffer " << i << " changed";

    // Two steps of the trajectory from the model prediction. Measured on PoCL: 0.45 mm and 0.31 deg,
    // about the optical axis (see TracksTheCameraAlongANoisyTrajectory); the bounds are about three
    // times that.
    const FrameResult next = pipeline.processFrame(f.frame(poses[3]).view());
    EXPECT_TRUE(next.fused);
    EXPECT_EQ(next.status, TrackingStatus::Ok) << nameOf(next.status);
    const PoseError error = poseError(next.T_volume_camera, poses[3]);
    std::cout << "after the failed frame: " << error.position * 1e3 << " mm, " << error.rotationDeg << " deg\n";
    EXPECT_LT(error.position, 1.5e-3);
    EXPECT_LT(error.rotationDeg, 0.9);
}

// A sequence that starts with a frame without valid depth: the frame changes nothing, the next one
// places the volume, and the frames after it are tracked, bit for bit like by a pipeline that never
// saw the empty frame.
TEST(Pipeline, PlacesTheVolumeWithTheFirstFrameThatHasValidDepths)
{
    const SceneFixture f;
    const std::vector<Eigen::Matrix4f> poses = synthetic::trajectory(3);
    Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
    Pipeline reference = makePipeline(f.intrinsics, f.settings);
    const FrameResult empty = pipeline.processFrame(emptyFrame(f).view());
    EXPECT_FALSE(empty.fused);
    EXPECT_EQ(empty.status, TrackingStatus::NotEnoughCorrespondences) << nameOf(empty.status);
    for (std::size_t i = 0; i < poses.size(); ++i) {
        const SensorFrame frame = f.frame(poses[i]);
        const FrameResult result = pipeline.processFrame(frame.view());
        EXPECT_TRUE(result.fused) << "frame " << i << ": " << nameOf(result.status);
        EXPECT_EQ(result.icp.has_value(), i > 0) << "frame " << i;
        EXPECT_TRUE(sameResult(result, reference.processFrame(frame.view()))) << "frame " << i;
    }
}

// Before the first successful tracking, a failing frame discards the placement if it has enough valid
// depths to place the volume itself. A first frame whose valid depths fill a centred window
// of 4.1% or 1.3% of the pixels (28 x 28 and 16 x 16 pixels, more than the 192 valid depths that the
// placement needs at 160 x 120 pixels) places the volume, but the complete next frame finds too few
// correspondences on level 2 of the model predicted from it, as would every later frame. The same
// holds if a dropout comes between the frames: it leaves the placement, and the failure of the frame
// after it discards the placement, with a window as the placing frame or as the failing frame. The
// volume is empty again, and the frame after the failed one places it again. From then on the frames
// are processed bit for bit like by a pipeline that starts with that frame.
TEST(Pipeline, DiscardsAPlacementBeforeTheFirstSuccessfulTrackingIfTheFailedFrameCouldPlaceIt)
{
    const SceneFixture f;
    const std::vector<Eigen::Matrix4f> poses = synthetic::trajectory(6);
    struct Case {
        const char* name;
        // The first frame places the volume and the last is not tracked. The frames between them are
        // dropouts.
        std::vector<SensorFrame> frames;
        double minInlierRatio = IcpSolverSettings{}.minInlierRatio;
    };
    const std::vector<Case> cases{
        {"a window of 28 x 28 pixels, then a complete frame", {windowFrame(f, poses[0], 28), f.frame(poses[1])}},
        {"a window of 16 x 16 pixels, then a complete frame", {windowFrame(f, poses[0], 16), f.frame(poses[1])}},
        {"a window of 28 x 28 pixels, a frame without valid depths, then a complete frame",
         {windowFrame(f, poses[0], 28), emptyFrame(f), f.frame(poses[2])}},
        {"a complete frame, a frame without valid depths, then a window of 28 x 28 pixels",
         {f.frame(poses[0]), emptyFrame(f), windowFrame(f, poses[2], 28)}},
        {"even with a ratio of zero the placement needs a successful tracking",
         {windowFrame(f, poses[0], 28), f.frame(poses[1])},
         0.}};
    for (const Case& c : cases) {
        SCOPED_TRACE(c.name);
        Settings settings = f.settings;
        settings.icp.solver.minInlierRatio = c.minInlierRatio;
        Pipeline pipeline = makePipeline(f.intrinsics, settings);
        const FrameResult placed = pipeline.processFrame(c.frames.front().view());
        ASSERT_TRUE(placed.fused);
        EXPECT_EQ(pipeline.placement(), VolumePlacement::Provisional);
        for (std::size_t i = 1; i + 1 < c.frames.size(); ++i) {
            EXPECT_FALSE(pipeline.processFrame(c.frames[i].view()).fused) << "frame " << i;
            EXPECT_EQ(pipeline.placement(), VolumePlacement::Provisional) << "frame " << i;
        }

        const FrameResult failed = pipeline.processFrame(c.frames.back().view());
        EXPECT_FALSE(failed.fused);
        EXPECT_EQ(failed.status, TrackingStatus::NotEnoughCorrespondences) << nameOf(failed.status);
        EXPECT_TRUE(failed.icp.has_value());
        EXPECT_EQ(failed.T_volume_camera.matrix(), Eigen::Matrix4d::Identity());
        EXPECT_EQ(pipeline.placement(), VolumePlacement::None);
        EXPECT_TRUE(isEmpty(pipeline.volume()));

        Pipeline reference = makePipeline(f.intrinsics, settings);
        for (std::size_t i = c.frames.size(); i < poses.size(); ++i) {
            const SensorFrame frame = f.frame(poses[i]);
            const FrameResult result = pipeline.processFrame(frame.view());
            EXPECT_TRUE(result.fused) << "frame " << i << ": " << nameOf(result.status);
            EXPECT_TRUE(sameResult(result, reference.processFrame(frame.view()))) << "frame " << i;
            EXPECT_EQ(pipeline.placement(),
                      i == c.frames.size() ? VolumePlacement::Provisional : VolumePlacement::Confirmed)
                << "frame " << i;
        }
        const std::vector<std::vector<float>> state = stateOf(pipeline);
        const std::vector<std::vector<float>> referenceState = stateOf(reference);
        for (std::size_t i = 0; i < state.size(); ++i)
            EXPECT_TRUE(sameValues(state[i], referenceState[i])) << "buffer " << i << " differs";
    }
}

// Two frames with a window of 4% of the pixels are tracked against each other: at 320 x 240 pixels they
// have enough correspondences on level 2 as well. The model that they give covers too little of a
// complete frame for its inlier ratio, so the placement stays provisional, and the first complete frame
// discards it. From the next one on, the frames are processed bit for bit like by a pipeline that starts
// with it, which confirms the placement with the frame after it.
TEST(Pipeline, PlacesTheVolumeAgainAfterTwoSparseFramesThatTrackEachOther)
{
    const SceneFixture f{.camera = synthetic::Intrinsics::tum().scaled(2)};
    const std::vector<Eigen::Matrix4f> poses = synthetic::trajectory(6);
    Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
    ASSERT_TRUE(pipeline.processFrame(windowFrame(f, poses[0], 56).view()).fused);
    const FrameResult sparse = pipeline.processFrame(windowFrame(f, poses[1], 56).view());
    ASSERT_TRUE(sparse.fused) << nameOf(sparse.status);
    ASSERT_TRUE(sparse.icp.has_value());
    EXPECT_EQ(pipeline.placement(), VolumePlacement::Provisional);

    const FrameResult failed = pipeline.processFrame(f.frame(poses[2]).view());
    EXPECT_FALSE(failed.fused);
    EXPECT_EQ(failed.T_volume_camera.matrix(), Eigen::Matrix4d::Identity());
    ASSERT_EQ(pipeline.placement(), VolumePlacement::None);
    EXPECT_TRUE(isEmpty(pipeline.volume()));

    Pipeline reference = makePipeline(f.intrinsics, f.settings);
    for (std::size_t i = 3; i < poses.size(); ++i) {
        SCOPED_TRACE(::testing::Message() << "frame " << i);
        const SensorFrame frame = f.frame(poses[i]);
        const FrameResult result = pipeline.processFrame(frame.view());
        EXPECT_TRUE(result.fused) << nameOf(result.status);
        EXPECT_EQ(result.icp.has_value(), i > 3);
        EXPECT_TRUE(sameResult(result, reference.processFrame(frame.view())));
        EXPECT_EQ(pipeline.placement(), i > 3 ? VolumePlacement::Confirmed : VolumePlacement::Provisional);
    }
}

// Only about 5% of the image measures the object. A sideways motion brings the background into
// the window instead, with just as many valid depths but none near the model.
TEST(Pipeline, KeepsTheModelOfASmallObjectThroughAFailedTracking)
{
    const SceneFixture f{.camera = synthetic::Intrinsics::tum().scaled(2)};
    Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
    const SensorFrame object = windowFrame(f, sideways(0.f), 64);
    ASSERT_TRUE(pipeline.processFrame(object.view()).fused);
    FrameResult tracked;
    for (const float x : {0.002f, 0.004f, 0.f}) {
        tracked = pipeline.processFrame(windowFrame(f, sideways(x), 64).view());
        ASSERT_TRUE(tracked.fused) << nameOf(tracked.status);
        ASSERT_TRUE(tracked.icp.has_value());
        ASSERT_EQ(pipeline.placement(), VolumePlacement::Provisional);
    }
    const std::vector<std::vector<float>> before = stateOf(pipeline);
    const FrameResult failed = pipeline.processFrame(windowFrame(f, sideways(0.7f), 64).view());
    EXPECT_FALSE(failed.fused);
    EXPECT_EQ(failed.T_volume_camera.matrix(), tracked.T_volume_camera.matrix());
    ASSERT_EQ(pipeline.placement(), VolumePlacement::Provisional);
    const std::vector<std::vector<float>> after = stateOf(pipeline);
    for (std::size_t i = 0; i < before.size(); ++i)
        EXPECT_TRUE(sameValues(after[i], before[i])) << "buffer " << i << " changed";

    const std::vector<float>& weights = after[1];
    const FrameResult next = pipeline.processFrame(object.view());
    EXPECT_TRUE(next.fused) << nameOf(next.status);
    EXPECT_TRUE(next.icp.has_value());
    EXPECT_EQ(pipeline.placement(), VolumePlacement::Provisional);
    EXPECT_TRUE(gpu::download<float>(testQueue(), pipeline.volume().weights()) != weights);
}

// What counts is the most inliers of a frame tracked in the placement, here of the second of three. At a
// ratio of 1/4, a failing frame with four valid depths per inlier of that frame leaves the placement,
// more than once, and one with one more valid depth discards it. The number does not outlive the
// placement: the first failure in the next one discards it.
TEST(Pipeline, ComparesTheMostInliersInThePlacementWithTheValidDepthsOfAFailingFrame)
{
    SceneFixture f{.camera = synthetic::Intrinsics::tum().scaled(2)};
    f.settings.icp.solver.minInlierRatio = 0.25;
    Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
    const SensorFrame object = windowFrame(f, sideways(0.f), 88);
    ASSERT_TRUE(pipeline.processFrame(object.view()).fused);
    std::vector<std::int64_t> inliers;
    for (const int window : {56, 88, 56}) {
        const FrameResult tracked = pipeline.processFrame(windowFrame(f, sideways(0.f), window).view());
        ASSERT_TRUE(tracked.fused && tracked.icp.has_value()) << nameOf(tracked.status);
        ASSERT_EQ(pipeline.placement(), VolumePlacement::Provisional);
        inliers.push_back(tracked.icp->inliers);
    }
    ASSERT_GT(inliers[1], inliers[0]);
    ASSERT_GT(inliers[1], inliers[2]);

    // A wall at 3 m, beyond the reach of the ICP, in the first pixels in row-major order
    const int depths = 4 * static_cast<int>(inliers[1]);
    SensorFrame wallFrame = emptyFrame(f);
    wallFrame.depth.reshape(1, 1).colRange(0, depths) = cv::Scalar(3.f * kDepthScale);
    for (int i = 0; i < 2; ++i) {
        EXPECT_FALSE(pipeline.processFrame(wallFrame.view()).fused);
        EXPECT_EQ(pipeline.placement(), VolumePlacement::Provisional);
    }
    wallFrame.depth.reshape(1, 1).col(depths) = cv::Scalar(3.f * kDepthScale);
    EXPECT_FALSE(pipeline.processFrame(wallFrame.view()).fused);
    ASSERT_EQ(pipeline.placement(), VolumePlacement::None);

    ASSERT_TRUE(pipeline.processFrame(object.view()).fused);
    EXPECT_FALSE(pipeline.processFrame(windowFrame(f, sideways(0.7f), 88).view()).fused);
    EXPECT_EQ(pipeline.placement(), VolumePlacement::None);
}

// Replay the same tracking with the confirmation threshold one inlier below, at and one above
// the count on this device. The pixel count is a power of two, so all three ratios are exact.
TEST(Pipeline, ConfirmsThePlacementAtTheInlierRatioOfAllPixels)
{
    SceneFixture f{.camera = {256.f, 256.f, 127.5f, 127.5f, 256, 256}};
    const SensorFrame frame = windowFrame(f, sideways(0.f), 96);
    Pipeline reference = makePipeline(f.intrinsics, f.settings);
    ASSERT_TRUE(reference.processFrame(frame.view()).fused);
    const FrameResult measured = reference.processFrame(frame.view());
    ASSERT_TRUE(measured.fused && measured.icp.has_value());
    for (const int extra : {-1, 0, 1}) {
        SCOPED_TRACE(::testing::Message() << "threshold minus inliers " << extra);
        f.settings.icp.solver.minInlierRatio =
            static_cast<double>(measured.icp->inliers + extra) / (f.camera.width * f.camera.height);
        Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
        ASSERT_TRUE(pipeline.processFrame(frame.view()).fused);
        ASSERT_TRUE(sameResult(pipeline.processFrame(frame.view()), measured));
        EXPECT_EQ(pipeline.placement(), extra > 0 ? VolumePlacement::Provisional : VolumePlacement::Confirmed);
        const FrameResult failed = pipeline.processFrame(wall(f.camera.width, f.camera.height, 0, 3.f).view());
        EXPECT_FALSE(failed.fused);
        EXPECT_EQ(pipeline.placement(), extra > 0 ? VolumePlacement::None : VolumePlacement::Confirmed);
    }
}

// A frame without valid depths (a dropout) has fewer valid depths than the placement needs, so it could
// not be tracked in any volume, and its failure says nothing about the placement: the volume and
// the model prediction stay, the frame is not fused, and the placement stays provisional. The frames
// after it are processed bit for bit like by a pipeline that never saw it. The first complete frame
// after it has enough inliers to confirm the placement.
TEST(Pipeline, KeepsAProvisionalPlacementThroughAFrameThatCannotPlaceTheVolume)
{
    const SceneFixture f;
    const std::vector<Eigen::Matrix4f> poses = synthetic::trajectory(6);
    Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
    Pipeline reference = makePipeline(f.intrinsics, f.settings);
    const SensorFrame first = f.frame(poses[0]);
    const FrameResult placed = pipeline.processFrame(first.view());
    ASSERT_TRUE(placed.fused);
    ASSERT_TRUE(sameResult(placed, reference.processFrame(first.view())));
    ASSERT_EQ(pipeline.placement(), VolumePlacement::Provisional);
    const std::vector<std::vector<float>> before = stateOf(pipeline);

    const FrameResult dropout = pipeline.processFrame(emptyFrame(f).view());
    EXPECT_FALSE(dropout.fused);
    EXPECT_EQ(dropout.status, TrackingStatus::NotEnoughCorrespondences) << nameOf(dropout.status);
    ASSERT_TRUE(dropout.icp.has_value());
    EXPECT_EQ(dropout.icp->inliers, 0);
    EXPECT_EQ(dropout.T_volume_camera.matrix(), placed.T_volume_camera.matrix());
    EXPECT_EQ(pipeline.placement(), VolumePlacement::Provisional);
    const std::vector<std::vector<float>> after = stateOf(pipeline);
    for (std::size_t i = 0; i < before.size(); ++i)
        EXPECT_TRUE(sameValues(after[i], before[i])) << "buffer " << i << " changed";

    for (std::size_t i = 2; i < poses.size(); ++i) {
        const SensorFrame frame = f.frame(poses[i]);
        const FrameResult result = pipeline.processFrame(frame.view());
        EXPECT_TRUE(result.fused) << "frame " << i << ": " << nameOf(result.status);
        EXPECT_TRUE(sameResult(result, reference.processFrame(frame.view()))) << "frame " << i;
        EXPECT_EQ(pipeline.placement(), VolumePlacement::Confirmed) << "frame " << i;
    }
    const std::vector<std::vector<float>> state = stateOf(pipeline);
    const std::vector<std::vector<float>> referenceState = stateOf(reference);
    for (std::size_t i = 0; i < state.size(); ++i)
        EXPECT_TRUE(sameValues(state[i], referenceState[i])) << "buffer " << i << " differs";
}

// Complete frames alternate with dropouts. The dropouts leave the placement, so the second complete
// frame is tracked against the model of the first with enough inliers to confirm the placement.
// Every complete frame is fused.
TEST(Pipeline, TracksCompleteFramesThatAlternateWithDropouts)
{
    const SceneFixture f;
    const std::vector<Eigen::Matrix4f> poses = synthetic::trajectory(8);
    Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
    Eigen::Isometry3d lastFused = Eigen::Isometry3d::Identity();
    for (std::size_t i = 0; i < poses.size(); ++i) {
        SCOPED_TRACE(::testing::Message() << "frame " << i);
        const bool dropout = i % 2 == 1;
        const SensorFrame frame = dropout ? emptyFrame(f) : f.frame(poses[i]);
        const FrameResult result = pipeline.processFrame(frame.view());
        EXPECT_EQ(result.fused, !dropout) << nameOf(result.status);
        EXPECT_EQ(result.status, dropout ? TrackingStatus::NotEnoughCorrespondences : TrackingStatus::Ok);
        // The first frame places the volume without the ICP
        EXPECT_EQ(result.icp.has_value(), i > 0);
        if (dropout)
            EXPECT_EQ(result.T_volume_camera.matrix(), lastFused.matrix());
        else
            lastFused = result.T_volume_camera;
        EXPECT_EQ(pipeline.placement(), i < 2 ? VolumePlacement::Provisional : VolumePlacement::Confirmed);
    }
}

// The frame after the placement has enough inliers to confirm it. A later frame whose
// tracking fails is not fused, and the pose and the model prediction of the last fused frame stay,
// also if the frame has enough valid depths to place the volume (a window of 28 x 28 pixels, which
// finds too few correspondences on level 2 of the complete model).
TEST(Pipeline, KeepsAPlacementThatATrackedFrameConfirmed)
{
    const SceneFixture f;
    const std::vector<Eigen::Matrix4f> poses = synthetic::trajectory(4);
    Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
    (void)pipeline.processFrame(f.frame(poses[0]).view());
    ASSERT_EQ(pipeline.placement(), VolumePlacement::Provisional);
    const FrameResult tracked = pipeline.processFrame(f.frame(poses[1]).view());
    ASSERT_TRUE(tracked.fused) << nameOf(tracked.status);
    EXPECT_EQ(pipeline.placement(), VolumePlacement::Confirmed);
    const std::vector<std::vector<float>> before = stateOf(pipeline);

    const FrameResult failed = pipeline.processFrame(windowFrame(f, poses[2], 28).view());
    EXPECT_FALSE(failed.fused);
    EXPECT_EQ(failed.status, TrackingStatus::NotEnoughCorrespondences) << nameOf(failed.status);
    EXPECT_EQ(failed.T_volume_camera.matrix(), tracked.T_volume_camera.matrix());
    EXPECT_EQ(pipeline.placement(), VolumePlacement::Confirmed);
    const std::vector<std::vector<float>> after = stateOf(pipeline);
    for (std::size_t i = 0; i < before.size(); ++i)
        EXPECT_TRUE(sameValues(after[i], before[i])) << "buffer " << i << " changed";
    EXPECT_TRUE(pipeline.processFrame(f.frame(poses[2]).view()).fused);
}

// A frame fused at a given pose confirms a provisional placement: the caller chose the frame of the
// volume, even for a placement that would otherwise be discarded. A later frame that is not tracked
// does not discard it, also if it has enough valid depths to place the volume.
TEST(Pipeline, KeepsAPlacementThatAGivenPoseConfirmed)
{
    const SceneFixture f;
    const std::vector<Eigen::Matrix4f> poses = synthetic::trajectory(3);
    Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
    const FrameResult placed = pipeline.processFrame(windowFrame(f, poses[0], 28).view());
    ASSERT_EQ(pipeline.placement(), VolumePlacement::Provisional);
    // The pose of the next camera in the volume that the frame placed
    const Eigen::Isometry3d T_volume_camera =
        compose(placed.T_volume_camera, isometry(poses[0]).inverse() * isometry(poses[1]));
    EXPECT_TRUE(pipeline.processFrame(f.frame(poses[1]).view(), T_volume_camera).fused);
    EXPECT_EQ(pipeline.placement(), VolumePlacement::Confirmed);
    const std::vector<std::vector<float>> before = stateOf(pipeline);

    const FrameResult failed = pipeline.processFrame(windowFrame(f, poses[2], 28).view());
    EXPECT_FALSE(failed.fused);
    EXPECT_EQ(failed.status, TrackingStatus::NotEnoughCorrespondences) << nameOf(failed.status);
    EXPECT_EQ(failed.T_volume_camera.matrix(), T_volume_camera.matrix());
    EXPECT_EQ(pipeline.placement(), VolumePlacement::Confirmed);
    const std::vector<std::vector<float>> after = stateOf(pipeline);
    for (std::size_t i = 0; i < before.size(); ++i)
        EXPECT_TRUE(sameValues(after[i], before[i])) << "buffer " << i << " changed";
}

// The sideways motions below are measured from the camera of the model prediction. The ICP finds
// such a motion from no motion up to about the 10 cm of IcpSettings::maxDistance. Beyond, the
// projective association pairs the frame with the model without the motion: measured on PoCL,
// 12 cm are tracked as no motion, with status Ok. The camera is 1 m in front of the scene.
TEST(Pipeline, ConstantVelocityStartsTheTrackingFromTheMotionOfTheFrameBefore)
{
    const SceneFixture f;
    Settings settings = f.settings;
    settings.constantVelocity = true;
    Pipeline pipeline = makePipeline(f.intrinsics, settings);
    Pipeline reference = makePipeline(f.intrinsics, f.settings); // starts from no motion
    for (Pipeline* p : {&pipeline, &reference})
        (void)p->processFrame(f.frame(sideways(0.f)).view(), isometry(sideways(0.f)));

    // 9 cm, from no motion in both pipelines
    const SensorFrame first = f.frame(sideways(0.09f));
    const FrameResult tracked = pipeline.processFrame(first.view());
    EXPECT_TRUE(sameResult(tracked, reference.processFrame(first.view())));
    ASSERT_EQ(tracked.status, TrackingStatus::Ok) << nameOf(tracked.status);

    // 12 cm more, from the 9 cm. Measured on PoCL: 0.81 mm and 0.052 deg.
    const SensorFrame second = f.frame(sideways(0.21f));
    const FrameResult fast = pipeline.processFrame(second.view());
    ASSERT_EQ(fast.status, TrackingStatus::Ok) << nameOf(fast.status);
    const PoseError error = poseError(fast.T_volume_camera, sideways(0.21f));
    std::cout << "12 cm after 9 cm: " << error.position * 1e3 << " mm, " << error.rotationDeg << " deg\n";
    EXPECT_LT(error.position, 2.5e-3);
    EXPECT_LT(error.rotationDeg, 0.15);
    // From no motion, the 12 cm are out of reach
    EXPECT_GT(poseError(reference.processFrame(second.view()).T_volume_camera, sideways(0.21f)).position, 0.1);
}

// With constant velocity, a frame 18 cm from the camera of the model prediction is tracked from
// the 9 cm of the frame before: the ICP finds the motion, which is implausible (more than the
// 15 cm of IcpSolverSettings::maxTranslation), and returns the initial guess. The frame is not
// fused, the pose and the model of the frame before stay, and the tracking of the next frame starts
// from no motion again, like that of a pipeline without constant velocity.
TEST(Pipeline, ConstantVelocityStartsFromNoMotionAfterAFailedFrame)
{
    const SceneFixture f;
    Settings settings = f.settings;
    settings.constantVelocity = true;
    Pipeline pipeline = makePipeline(f.intrinsics, settings);
    Pipeline reference = makePipeline(f.intrinsics, f.settings);
    for (Pipeline* p : {&pipeline, &reference})
        (void)p->processFrame(f.frame(sideways(0.f)).view(), isometry(sideways(0.f)));
    const SensorFrame first = f.frame(sideways(0.09f));
    const FrameResult tracked = pipeline.processFrame(first.view());
    ASSERT_TRUE(sameResult(tracked, reference.processFrame(first.view())));
    const std::vector<std::vector<float>> before = stateOf(pipeline);

    const FrameResult implausible = pipeline.processFrame(f.frame(sideways(0.27f)).view());
    EXPECT_EQ(implausible.status, TrackingStatus::Implausible) << nameOf(implausible.status);
    EXPECT_FALSE(implausible.fused);
    EXPECT_EQ(implausible.T_volume_camera.matrix(), tracked.T_volume_camera.matrix());
    const std::vector<std::vector<float>> after = stateOf(pipeline);
    for (std::size_t i = 0; i < before.size(); ++i)
        EXPECT_TRUE(sameValues(after[i], before[i])) << "buffer " << i << " changed";

    // 6 cm back from the 9 cm: the guess of the 9 cm would start 3 cm off
    const SensorFrame next = f.frame(sideways(0.15f));
    const FrameResult result = pipeline.processFrame(next.view());
    EXPECT_EQ(result.status, TrackingStatus::Ok) << nameOf(result.status);
    EXPECT_TRUE(sameResult(result, reference.processFrame(next.view())));
}

// A given pose replaces the tracking: the motion from the frame before is unknown, so the tracking of
// the next frame starts from no motion, like that of a pipeline without constant velocity.
TEST(Pipeline, ConstantVelocityStartsFromNoMotionAfterAGivenPose)
{
    const SceneFixture f;
    Settings settings = f.settings;
    settings.constantVelocity = true;
    Pipeline pipeline = makePipeline(f.intrinsics, settings);
    Pipeline reference = makePipeline(f.intrinsics, f.settings);
    const SensorFrame first = f.frame(sideways(0.09f));
    const SensorFrame given = f.frame(sideways(0.12f));
    const SensorFrame next = f.frame(sideways(0.18f));
    for (Pipeline* p : {&pipeline, &reference})
        (void)p->processFrame(f.frame(sideways(0.f)).view(), isometry(sideways(0.f)));
    ASSERT_TRUE(sameResult(pipeline.processFrame(first.view()), reference.processFrame(first.view())));
    for (Pipeline* p : {&pipeline, &reference})
        (void)p->processFrame(given.view(), isometry(sideways(0.12f)));

    // 6 cm from the given pose: the guess of the 9 cm would start 3 cm off
    const FrameResult result = pipeline.processFrame(next.view());
    EXPECT_EQ(result.status, TrackingStatus::Ok) << nameOf(result.status);
    EXPECT_TRUE(sameResult(result, reference.processFrame(next.view())));
}

// The application compares the depth of the measurement with the model and shows it. It is the raw depth
// of the frame in metres, bit for bit, and NaN where it is not in the depth range.
TEST(Pipeline, MeasuresTheRawDepthInMetres)
{
    // Every raw depth once, in the units of the TUM sequences and in millimetres
    const Intrinsics intrinsics{200.f, 200.f, 127.5f, 127.5f, 256, 256};
    const DepthRange depthRange{0.5f, 4.f};
    for (const float depthScale : {kDepthScale, 1000.f}) {
        SensorFrame frame{cv::Mat(256, 256, CV_16UC1), cv::Mat(), depthScale};
        std::vector<float> expected(65536);
        for (int i = 0; i < 65536; ++i) {
            frame.depth.at<std::uint16_t>(i / 256, i % 256) = static_cast<std::uint16_t>(i);
            const float metres = static_cast<float>(i) * (1.f / depthScale);
            expected[static_cast<std::size_t>(i)] =
                depthRange.contains(metres) ? metres : std::numeric_limits<float>::quiet_NaN();
        }
        Pipeline pipeline =
            makePipeline(intrinsics, Settings{.volume = {.resolution = 32}, .depthRange = depthRange});
        (void)pipeline.processFrame(frame.view());

        EXPECT_TRUE(sameValues(gpu::download<float>(testQueue(), pipeline.frame().depth()), expected))
            << depthScale;
    }
}

} // namespace kinfu::test
