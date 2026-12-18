// Tests of the pipeline: the reconstruction of an analytic scene, the placement of the volume and the
// frames that it fuses.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>

#include "depth_image.hpp"
#include "kinfu/gpu/buffer.hpp"
#include "kinfu/pipeline.hpp"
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
    for (const Eigen::Matrix4f& pose : synthetic::trajectory(3)) {
        const FrameResult result = pipeline.processFrame(f.frame(pose).view(), isometry(pose));
        EXPECT_TRUE(result.fused);
        EXPECT_EQ(result.status, TrackingStatus::Ok);
        EXPECT_EQ(result.T_volume_camera.matrix(), isometry(pose).matrix());
        EXPECT_FALSE(result.icp.has_value()) << "the pipeline does not track the camera";
        EXPECT_GT(result.timings.preprocessing, 0.);
        EXPECT_GT(result.timings.integration, 0.);
        EXPECT_GT(result.timings.raycast, 0.);

        const std::vector<float> weights = gpu::download<float>(testQueue(), pipeline.volume().weights());
        EXPECT_TRUE(weights != previousWeights) << "the frame was not fused";
        previousWeights = weights;

        // The measurement is level 0 of the pyramid of the frame, not the model predicted at its pose
        const SurfaceMaps measurement = pipeline.measurement();
        preprocessing.computeCurrent(measurement.depth, measured);
        const std::vector<float> vertices = gpu::download<float>(testQueue(), measurement.vertices);
        EXPECT_TRUE(sameValues(vertices, gpu::download<float>(testQueue(), measured.level(0).vertices)));
        EXPECT_TRUE(sameValues(gpu::download<float>(testQueue(), measurement.normals),
                               gpu::download<float>(testQueue(), measured.level(0).normals)));
        EXPECT_FALSE(sameValues(vertices, gpu::download<float>(testQueue(), pipeline.model().vertices)));
    }
}

TEST(Pipeline, RejectsLaterFramesWithoutAPoseWithoutChangingTheModel)
{
    const SceneFixture f;
    Pipeline pipeline = makePipeline(f.intrinsics, f.settings);
    const std::vector<Eigen::Matrix4f> poses = synthetic::trajectory(2);
    (void)pipeline.processFrame(f.frame(poses[0]).view(), isometry(poses[0]));
    const std::vector<float> weights = gpu::download<float>(testQueue(), pipeline.volume().weights());
    const std::vector<float> predictedDepth = gpu::download<float>(testQueue(), pipeline.model().depth);

    EXPECT_THROW((void)pipeline.processFrame(f.frame(poses[1]).view()), std::invalid_argument);
    EXPECT_TRUE(gpu::download<float>(testQueue(), pipeline.volume().weights()) == weights);
    EXPECT_TRUE(sameValues(gpu::download<float>(testQueue(), pipeline.model().depth), predictedDepth));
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
                                               gpu::download<float>(testQueue(), pipeline.measurement().depth)};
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

TEST(Pipeline, FirstFrameWithoutValidDepthPlacesTheVolumeAtItsCamera)
{
    const Intrinsics intrinsics{50.f, 40.f, 19.5f, 14.5f, 40, 30};
    Pipeline pipeline = makePipeline(intrinsics, Settings{.volume = {.resolution = 32}});
    const FrameResult result = pipeline.processFrame(wall(40, 30, 40, 1.f).view());
    EXPECT_TRUE(result.fused);
    EXPECT_EQ(result.T_volume_camera.matrix(), Eigen::Matrix4d::Identity());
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
    EXPECT_THROW(makePipeline({0.f, 40.f, 19.5f, 14.5f, 40, 30}, Settings{}), std::invalid_argument);
    // Level 2 of the pyramid would have no pixels
    EXPECT_THROW(makePipeline({50.f, 40.f, 1.5f, 1.5f, 3, 4}, Settings{.volume = {.resolution = 32}}),
                 std::invalid_argument);
    // Rejected before any buffer is allocated: the raycast of a frame could take seconds
    EXPECT_THROW(makePipeline({2000.f, 2000.f, 1919.5f, 1079.5f, 3840, 2160}, Settings{.volume = {.resolution = 298}}),
                 std::invalid_argument);
}

// The application converts the depth on the host for the ICP of OpenCV and the model agreement. It
// must be the depth that the pipeline fuses.
TEST(MetricDepth, IsTheDepthOfThePipeline)
{
    // Every raw depth once, in the units of the TUM sequences and in millimetres
    const Intrinsics intrinsics{200.f, 200.f, 127.5f, 127.5f, 256, 256};
    const DepthRange depthRange{0.5f, 4.f};
    for (const float depthScale : {kDepthScale, 1000.f}) {
        SensorFrame frame{cv::Mat(256, 256, CV_16UC1), cv::Mat(), depthScale};
        for (int i = 0; i < 65536; ++i)
            frame.depth.at<std::uint16_t>(i / 256, i % 256) = static_cast<std::uint16_t>(i);
        Pipeline pipeline =
            makePipeline(intrinsics, Settings{.volume = {.resolution = 32}, .depthRange = depthRange});
        (void)pipeline.processFrame(frame.view());

        const cv::Mat hostDepth = app::metricDepth(frame.depth, depthScale, depthRange);
        const std::vector<float> deviceDepth = gpu::download<float>(testQueue(), pipeline.measurement().depth);
        EXPECT_TRUE(sameValues(std::vector<float>(hostDepth.begin<float>(), hostDepth.end<float>()), deviceDepth))
            << depthScale;
    }
}

} // namespace kinfu::test
