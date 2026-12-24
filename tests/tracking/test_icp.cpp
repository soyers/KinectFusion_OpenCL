// The full ICP on rendered views of the analytic scene: preprocessing of the current frame, model
// pyramid from analytic vertex and normal maps, tracking.
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <numbers>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "icp_checks.hpp"
#include "icp_program.hpp"
#include "icp_solver.hpp"
#include "kinfu/gpu/buffer.hpp"
#include "kinfu/icp.hpp"
#include "kinfu/input_frame.hpp"
#include "kinfu/pose.hpp"
#include "kinfu/preprocessing.hpp"
#include "point_scenes.hpp"
#include "rendered_scenes.hpp"
#include "se3.hpp"
#include "tracking_environment.hpp"

namespace kinfu::test {
namespace {

struct Motion {
    std::string name;
    Eigen::Isometry3d T_prev_camera;
};

// Motions of up to 5 cm and 5 deg between the model and the current frame.
std::vector<Motion> motions()
{
    const Eigen::Vector3d none = Eigen::Vector3d::Zero();
    return {
        {"5 cm along x", motion(Eigen::Vector3d::UnitX(), 0., {0.05, 0., 0.})},
        {"5 cm along y", motion(Eigen::Vector3d::UnitX(), 0., {0., 0.05, 0.})},
        {"5 cm along z", motion(Eigen::Vector3d::UnitX(), 0., {0., 0., 0.05})},
        {"5 deg about x", motion(Eigen::Vector3d::UnitX(), 5., none)},
        {"5 deg about y", motion(Eigen::Vector3d::UnitY(), 5., none)},
        {"5 deg about z", motion(Eigen::Vector3d::UnitZ(), 5., none)},
        {"3.5 cm and 3.5 deg", motion({1., -1., 0.5}, 3.5, {-0.02, 0.02, -0.02})},
        {"5 cm and 5 deg", motion({-0.5, 1., 0.3}, 5., {0.03, -0.03, 0.025})},
    };
}

class IcpTest : public ::testing::Test {
protected:
    explicit IcpTest(const synthetic::Intrinsics& imageCamera = synthetic::Intrinsics::tum())
        : camera(imageCamera)
    {
    }

    const TrackingEnvironment& env = trackingEnvironment();
    const synthetic::Intrinsics camera;
    const Intrinsics intrinsics = toKinfu(camera);
    // The model camera looks at the scene from about 1 m (far scene: 3 m).
    const Eigen::Isometry3d modelPose = toIsometry(synthetic::trajectory(2)[0]);
    InputFrame input = makeInputFrame(intrinsics, DepthRange{0.01f, 4.f});
    Preprocessing preprocessing{env.context, env.queue, env.preprocessing, intrinsics};
    VertexNormalPyramid current{env.context, intrinsics};
    VertexNormalPyramid model{env.context, intrinsics};

    void predictModel(const synthetic::Scene& scene)
    {
        upload(env.queue, model.level(0),
               modelMaps(synthetic::render(scene, camera, modelPose.matrix().cast<float>()), intrinsics));
        preprocessing.computeModel(model);
    }

    void observe(const synthetic::Scene& scene, const Eigen::Isometry3d& T_prev_camera,
                 std::optional<std::uint32_t> noiseSeed)
    {
        const Eigen::Matrix4f pose = (modelPose * T_prev_camera).matrix().cast<float>();
        cv::Mat depth = synthetic::render(scene, camera, pose).depth;
        if (noiseSeed)
            depth = synthetic::withSensorNoise(depth, *noiseSeed);
        computeCurrent(rawDepth(depth));
    }

    // A current frame without any measurement.
    void observeNothing()
    {
        const auto pixels = static_cast<std::size_t>(intrinsics.width * intrinsics.height);
        computeCurrent(std::vector<std::uint16_t>(pixels, 0));
    }

    void computeCurrent(const std::vector<std::uint16_t>& raw)
    {
        input.upload(tumDepthFrame(raw, intrinsics));
        preprocessing.computeCurrent(input.depth(), current);
    }

    // Tracks all motions from the identity and expects them to be recovered within the bounds.
    // Gauss-Newton converges quickly on these scenes (measured: at most 3 of the 10 iterations on
    // level 0), so level 0 must end early by the update criterion; the test asserts only that it
    // ends before its last iteration.
    void expectRecovery(const synthetic::Scene& scene, std::optional<std::uint32_t> noiseSeed, double maxTranslation,
                        double maxRotationDeg)
    {
        predictModel(scene);
        const IcpSettings settings{};
        Icp icp(env.context, env.queue, env.icp, intrinsics, settings);
        for (const Motion& m : motions()) {
            observe(scene, m.T_prev_camera, noiseSeed);
            const IcpResult result = icp.track(current, model, Eigen::Isometry3d::Identity());
            ASSERT_EQ(result.status, TrackingStatus::Ok) << m.name;
            const PoseError error = poseError(result.T_prev_camera, m.T_prev_camera);
            EXPECT_LT(error.translation, maxTranslation) << m.name;
            EXPECT_LT(error.rotationDeg, maxRotationDeg) << m.name;
            EXPECT_EQ(result.statistics.constrainedDirections, 6) << m.name;
            EXPECT_TRUE(result.statistics.converged) << m.name;
            EXPECT_LT(result.statistics.iterations[0], settings.iterations[0]) << m.name;
            // Of the last reduction: the inliers are valid points of the current frame
            EXPECT_GT(result.statistics.inliers, 0) << m.name;
            EXPECT_GE(result.statistics.validPoints, result.statistics.inliers) << m.name;
            std::cout << m.name << ": error " << error.translation * 1e3 << " mm, " << error.rotationDeg
                      << " deg, iterations " << result.statistics.iterations[2] << "/"
                      << result.statistics.iterations[1] << "/" << result.statistics.iterations[0] << ", inliers "
                      << result.statistics.inliers << ", rmse " << result.statistics.rmse * 1e3 << " mm\n";
        }
    }
};

// Images whose levels, 203 x 151 to 50 x 37 pixels, are no multiples of the work-groups, so that the launches of
// the preprocessing are larger than the images
class IcpTestWithPartialWorkGroups : public IcpTest {
protected:
    IcpTestWithPartialWorkGroups()
        : IcpTest({172.4f, 172.2f, 101.f, 75.f, 203, 151})
    {
    }
};

// The bounds of the recovery tests are about three times the largest errors measured on PoCL and
// on an AMD Renoir iGPU (rusticl), which agree within 0.001 mm: without noise 0.066 mm and
// 0.0069 deg, with noise 0.082 mm and 0.021 deg in the default scene and 0.219 mm and 0.033 deg
// in the far scene.
TEST_F(IcpTest, RecoversMotionsWithoutNoise)
{
    expectRecovery(synthetic::defaultScene(), std::nullopt, 0.2e-3, 0.02);
}

TEST_F(IcpTest, RecoversMotionsWithNoise)
{
    expectRecovery(synthetic::defaultScene(), 23, 0.25e-3, 0.065);
}

TEST_F(IcpTest, RecoversMotionsWithNoiseInTheFarScene)
{
    expectRecovery(synthetic::farScene(), 29, 0.65e-3, 0.1);
}

// Started at the true motion, the first Gauss-Newton step on every level is tiny on noise-free
// data: the current and the model pyramid only agree at the truth if every level's vertices and
// projections use the camera of Intrinsics::level. Measured on PoCL and the iGPU: at most
// 0.082 mm and 0.026 deg on level 2, 0.068 mm and 0.0068 deg on levels 1 and 0; the bounds are
// about three times that. The convention of 2 x 2 block averaging, (cx + 0.5) 2^-l - 0.5 for cx
// and cy, shifts level 1 by 1/4 and level 2 by 3/8 of a pixel: first steps of 1.0 to 1.1 mm on
// level 1 and of 3.1 to 3.3 mm and 0.18 to 0.21 deg on level 2.
TEST_F(IcpTest, TruthIsAFixedPointOnEveryLevel)
{
    constexpr double kMaxTranslation = 0.25e-3;
    constexpr std::array<double, kPyramidLevels> kMaxRotationDeg{0.02, 0.02, 0.08};
    const synthetic::Scene scene = synthetic::defaultScene();
    predictModel(scene);
    const IcpSettings settings{};
    Icp icp(env.context, env.queue, env.icp, intrinsics, settings);
    const IcpSolver solver(settings.solver);
    for (const Motion& m : motions()) {
        observe(scene, m.T_prev_camera, std::nullopt);
        for (int l = kPyramidLevels - 1; l >= 0; --l) {
            const Intrinsics level = intrinsics.level(l);
            const IcpSystem system =
                IcpSystem::fromSums(sumsOf(iterateOnce(icp, current, model, l, m.T_prev_camera)));
            const IcpStep step = solver.solve(system, std::int64_t{level.width} * level.height);
            ASSERT_EQ(step.status, TrackingStatus::Ok) << m.name << ", level " << l;
            const double translation = step.x.tail<3>().norm();
            const double rotationDeg = step.x.head<3>().norm() * 180. / std::numbers::pi;
            EXPECT_LT(translation, kMaxTranslation) << m.name << ", level " << l;
            EXPECT_LT(rotationDeg, kMaxRotationDeg[static_cast<std::size_t>(l)]) << m.name << ", level " << l;
            std::cout << m.name << ", level " << l << ": first step " << translation * 1e3 << " mm, " << rotationDeg
                      << " deg\n";
        }
    }
}

// The tracking with a host in the loop, the reference of Icp::track: every iteration reads its sums
// back, solves them with the solver on the host and updates the pose in double.
IcpResult trackWithHostSolver(Icp& icp, const Intrinsics& intrinsics, const IcpSettings& settings,
                              const VertexNormalPyramid& current, const VertexNormalPyramid& model,
                              const Eigen::Isometry3d& initialGuess)
{
    const IcpSolver solver(settings.solver);
    IcpResult result{TrackingStatus::Ok, initialGuess, {}};
    IcpStatistics& statistics = result.statistics;
    IcpSystem system{};
    for (int l = kPyramidLevels - 1; l >= 0; --l) {
        const Intrinsics level = intrinsics.level(l);
        const auto index = static_cast<std::size_t>(l);
        for (int i = 0; i < settings.iterations[index]; ++i) {
            system = IcpSystem::fromSums(sumsOf(iterateOnce(icp, current, model, l, result.T_prev_camera)));
            const IcpStep step = solver.solve(system, std::int64_t{level.width} * level.height);
            statistics.iterations[index] = i + 1;
            statistics.inliers = std::llround(system.inliers);
            statistics.validPoints = std::llround(system.validPoints);
            statistics.rmse = system.inliers > 0. ? std::sqrt(system.squaredResidualSum / system.inliers) : 0.;
            statistics.minEigenvalueRatio = step.minEigenvalueRatio;
            statistics.constrainedDirections = step.constrainedDirections;
            if (step.status != TrackingStatus::Ok)
                return {step.status, initialGuess, statistics};
            result.T_prev_camera = applyIncrement(step.x, result.T_prev_camera);
            // The rounding, a few 1e-9 m for such small steps, must not decide about the end of a level
            if (settings.minUpdate > 0.) {
                EXPECT_GT(std::abs(step.displacement - settings.minUpdate), 1e-8)
                    << "level " << l << ", iteration " << i;
            }
            if (step.displacement < settings.minUpdate) {
                statistics.converged = l == 0;
                break;
            }
        }
    }
    result.status = checkPlausibility(settings.solver, result.T_prev_camera, system.inliers, system.validPoints);
    if (result.status != TrackingStatus::Ok)
        result.T_prev_camera = initialGuess;
    return result;
}

// The device tracks like the solver on the host: the same iterations on every level, the same pose up to
// the rounding of float, the same statistics and the same failures. The pose bounds are three to four
// times the largest differences measured, 9e-8 m on the integrated GPU and 3.6e-6 deg on PoCL.
TEST_F(IcpTest, TracksLikeTheHostSolver)
{
    const synthetic::Scene scene = synthetic::defaultScene();
    predictModel(scene);
    const auto compare = [&](const Motion& m, const IcpSettings& settings, TrackingStatus status = TrackingStatus::Ok) {
        SCOPED_TRACE(m.name);
        Icp icp(env.context, env.queue, env.icp, intrinsics, settings);
        observe(scene, m.T_prev_camera, 23);
        const IcpResult expected =
            trackWithHostSolver(icp, intrinsics, settings, current, model, Eigen::Isometry3d::Identity());
        const IcpResult actual = icp.track(current, model, Eigen::Isometry3d::Identity());
        ASSERT_EQ(expected.status, status) << nameOf(expected.status);
        EXPECT_EQ(actual.status, status) << nameOf(actual.status);
        const PoseError difference = poseError(actual.T_prev_camera, expected.T_prev_camera);
        EXPECT_LT(difference.translation, 3e-7);
        EXPECT_LT(difference.rotationDeg, 1.5e-5);
        EXPECT_TRUE(isRigid(actual.T_prev_camera));
        // The rotation that the iterations ended with, before the host makes it orthonormal
        const Eigen::Matrix3d rotation = poseOf(detail::IcpCommands::readState(icp)).linear();
        const double drift = (rotation.transpose() * rotation - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff();
        EXPECT_LT(drift, 3e-6);
        EXPECT_EQ(actual.statistics.iterations, expected.statistics.iterations);
        EXPECT_EQ(actual.statistics.converged, expected.statistics.converged);
        // The rounding of the pose can move a point to the next pixel
        EXPECT_LE(std::abs(actual.statistics.inliers - expected.statistics.inliers), 2);
        EXPECT_EQ(actual.statistics.validPoints, expected.statistics.validPoints);
        EXPECT_NEAR(actual.statistics.rmse, expected.statistics.rmse, 1e-7);
        EXPECT_EQ(actual.statistics.constrainedDirections, expected.statistics.constrainedDirections);
        EXPECT_NEAR(actual.statistics.minEigenvalueRatio, expected.statistics.minEigenvalueRatio, 1e-6);
        std::cout << m.name << ": difference " << difference.translation * 1e3 << " mm, " << difference.rotationDeg
                  << " deg, iterations " << actual.statistics.iterations[2] << "/" << actual.statistics.iterations[1]
                  << "/" << actual.statistics.iterations[0] << ", inliers " << actual.statistics.inliers << " and "
                  << expected.statistics.inliers << ", drift of the rotation " << drift << "\n";
    };
    for (const Motion& m : motions())
        compare(m, {});
    // Every iteration of every level
    IcpSettings all{};
    all.minUpdate = 0.;
    compare(motions().back(), all);

    IcpSettings strict{};
    strict.solver.minInlierFraction = 1.;
    compare(motions().front(), strict, TrackingStatus::NotEnoughCorrespondences);
    IcpSettings slow{};
    slow.solver.maxTranslation = 0.001;
    compare(motions().front(), slow, TrackingStatus::Implausible);
}

// The only command of track that is not a kernel is the read of the result, the last one, however many
// iterations run. A read per iteration, about 12 per frame of fr1/xyz, met the latency of a busy host
// each time.
TEST_F(IcpTest, ReadsTheDeviceOnceAfterTheLastIteration)
{
    const synthetic::Scene scene = synthetic::defaultScene();
    predictModel(scene);
    observe(scene, motions().front().T_prev_camera, std::nullopt);
    Icp icp(env.context, env.queue, env.icp, intrinsics, {});
    std::vector<cl::Event> events;
    ASSERT_EQ(icp.track(current, model, Eigen::Isometry3d::Identity(), &events).status, TrackingStatus::Ok);
    ASSERT_FALSE(events.empty());
    EXPECT_EQ(events.back().getInfo<CL_EVENT_COMMAND_TYPE>(), static_cast<cl_command_type>(CL_COMMAND_READ_BUFFER));
    events.pop_back();
    for (const cl::Event& event : events)
        EXPECT_EQ(event.getInfo<CL_EVENT_COMMAND_TYPE>(), static_cast<cl_command_type>(CL_COMMAND_NDRANGE_KERNEL));
}

// A frame is tracked against several models at once like against each of them alone, bit for bit, also when one
// of them fails: here the second one, which has no surface.
TEST_F(IcpTestWithPartialWorkGroups, TracksAgainstSeveralModelsAtOnce)
{
    constexpr int kModels = 3;
    const synthetic::Scene scene = synthetic::defaultScene();
    observe(scene, motions().back().T_prev_camera, 23);
    VertexNormalPyramid models{env.context, intrinsics, kModels};
    Icp single(env.context, env.queue, env.icp, intrinsics, {});
    Icp several(env.context, env.queue, env.icp, intrinsics, {}, kModels);
    const Eigen::Isometry3d guess = motion(Eigen::Vector3d::UnitY(), 1., {0.01, 0., 0.});

    // Level 0 of the models: the prediction from the pose of the model, nothing, and one turned by 2 deg
    std::vector<HostMaps> maps;
    for (const double angle : {0., 2.}) {
        const Eigen::Isometry3d pose = modelPose * motion(Eigen::Vector3d::UnitX(), angle, {0., 0., 0.});
        maps.push_back(modelMaps(synthetic::render(scene, camera, pose.matrix().cast<float>()), intrinsics));
    }
    maps.insert(maps.begin() + 1, HostMaps(intrinsics.width, intrinsics.height));
    const auto imageOf = [&](const cl::Buffer& buffer, const HostMaps& size, int image) {
        const std::size_t values = 3 * size.pixels();
        return gpu::download<float>(env.queue, buffer, static_cast<std::size_t>(image) * values, values);
    };
    std::vector<IcpResult> expected;
    std::vector<std::vector<HostMaps>> levels; // of each model
    for (int k = 0; k < kModels; ++k) {
        const HostMaps& level0 = maps[static_cast<std::size_t>(k)];
        const std::size_t bytes = 3 * sizeof(float) * level0.pixels();
        const std::size_t offset = static_cast<std::size_t>(k) * bytes;
        env.queue.enqueueWriteBuffer(models.level(0).vertices, CL_TRUE, offset, bytes, level0.vertices.data());
        env.queue.enqueueWriteBuffer(models.level(0).normals, CL_TRUE, offset, bytes, level0.normals.data());
        upload(env.queue, model.level(0), level0);
        preprocessing.computeModel(model);
        levels.emplace_back();
        for (int l = 0; l < kPyramidLevels; ++l)
            levels.back().push_back(download(env.queue, model.level(l)));
        expected.push_back(single.track(current, model, guess));
    }
    ASSERT_EQ(expected[0].status, TrackingStatus::Ok);
    ASSERT_EQ(expected[1].status, TrackingStatus::NotEnoughCorrespondences);
    ASSERT_EQ(expected[2].status, TrackingStatus::Ok);

    preprocessing.computeModel(models, kModels);
    for (int k = 0; k < kModels; ++k) {
        for (int l = 0; l < kPyramidLevels; ++l) {
            const HostMaps& level = levels[static_cast<std::size_t>(k)][static_cast<std::size_t>(l)];
            const std::vector<float> vertices = imageOf(models.level(l).vertices, level, k);
            const std::vector<float> normals = imageOf(models.level(l).normals, level, k);
            EXPECT_EQ(std::memcmp(vertices.data(), level.vertices.data(), vertices.size() * sizeof(float)), 0)
                << "model " << k << ", level " << l;
            EXPECT_EQ(std::memcmp(normals.data(), level.normals.data(), normals.size() * sizeof(float)), 0)
                << "model " << k << ", level " << l;
        }
    }
    for (const int count : {kModels, 1}) {
        const std::vector<IcpResult> results = several.trackAll(current, models, count, guess);
        ASSERT_EQ(results.size(), static_cast<std::size_t>(count));
        for (std::size_t k = 0; k < results.size(); ++k) {
            SCOPED_TRACE("model " + std::to_string(k) + " of " + std::to_string(count));
            EXPECT_EQ(results[k].status, expected[k].status);
            EXPECT_EQ(results[k].T_prev_camera.matrix(), expected[k].T_prev_camera.matrix());
            EXPECT_EQ(results[k].statistics.iterations, expected[k].statistics.iterations);
            EXPECT_EQ(results[k].statistics.inliers, expected[k].statistics.inliers);
            EXPECT_EQ(results[k].statistics.rmse, expected[k].statistics.rmse);
            EXPECT_EQ(results[k].statistics.minEigenvalueRatio, expected[k].statistics.minEigenvalueRatio);
        }
    }

    EXPECT_THROW(Icp(env.context, env.queue, env.icp, intrinsics, {}, 0), std::invalid_argument);
    EXPECT_THROW((void)several.trackAll(current, models, 0, guess), std::invalid_argument);
    EXPECT_THROW((void)several.trackAll(current, models, kModels + 1, guess), std::invalid_argument);
    EXPECT_THROW((void)several.trackAll(current, model, 2, guess), std::invalid_argument);
    EXPECT_THROW((void)single.trackAll(current, models, 2, guess), std::invalid_argument);
    EXPECT_THROW(preprocessing.computeModel(models, kModels + 1), std::invalid_argument);
}

// A failed frame leaves the initial guess as its result.
TEST_F(IcpTest, EmptyInputHasNotEnoughCorrespondences)
{
    predictModel(synthetic::defaultScene());
    observeNothing();
    Icp icp(env.context, env.queue, env.icp, intrinsics, {});
    const Eigen::Isometry3d guess = motion(Eigen::Vector3d::UnitY(), 2., {0.03, 0., 0.01});
    const IcpResult result = icp.track(current, model, guess);
    EXPECT_EQ(result.status, TrackingStatus::NotEnoughCorrespondences);
    EXPECT_TRUE(result.T_prev_camera.isApprox(guess, 0.));
    EXPECT_EQ(result.statistics.iterations[2], 1);
}

// Only a small part of the current frame is covered by the model: the motion is found, but the
// level-0 inlier ratio is below 10 %.
TEST_F(IcpTest, LowInlierRatioIsImplausible)
{
    const synthetic::Scene scene = synthetic::defaultScene();
    HostMaps maps = modelMaps(synthetic::render(scene, camera, modelPose.matrix().cast<float>()), intrinsics);
    for (int v = 0; v < intrinsics.height; ++v) {
        for (int u = 0; u < intrinsics.width; ++u) {
            if (u < 200 || u >= 360 || v < 200 || v >= 290) {
                const auto i = static_cast<std::size_t>(v * intrinsics.width + u);
                maps.setVertex(i, Eigen::Vector3f::Constant(std::nanf("")));
                maps.setNormal(i, Eigen::Vector3f::Constant(std::nanf("")));
            }
        }
    }
    upload(env.queue, model.level(0), maps);
    preprocessing.computeModel(model);
    observe(scene, Eigen::Isometry3d::Identity(), std::nullopt);
    Icp icp(env.context, env.queue, env.icp, intrinsics, {});
    const IcpResult result = icp.track(current, model, Eigen::Isometry3d::Identity());
    EXPECT_EQ(result.status, TrackingStatus::Implausible);
    EXPECT_TRUE(result.T_prev_camera.isApprox(Eigen::Isometry3d::Identity(), 0.));
    // The statistics show why: the valid points of the current frame are the denominator of the ratio
    const IcpStatistics& statistics = result.statistics;
    EXPECT_GT(statistics.inliers, 0);
    EXPECT_LT(static_cast<double>(statistics.inliers),
              IcpSolverSettings{}.minInlierRatio * static_cast<double>(statistics.validPoints));
}

// A frame 9 cm away is tracked from the identity. A frame 18 cm away, more than the 15 cm a frame
// may plausibly move, is tracked from a guess of 9 cm to 18 cm: Implausible, with the guess as the
// result.
TEST_F(IcpTest, LargeMotionIsImplausible)
{
    const synthetic::Scene scene = synthetic::defaultScene();
    predictModel(scene);
    Icp icp(env.context, env.queue, env.icp, intrinsics, {});
    const Eigen::Isometry3d step = motion(Eigen::Vector3d::UnitX(), 0., {0., 0., 0.09});

    observe(scene, step, std::nullopt);
    const IcpResult first = icp.track(current, model, Eigen::Isometry3d::Identity());
    ASSERT_EQ(first.status, TrackingStatus::Ok);
    EXPECT_LT(poseError(first.T_prev_camera, step).translation, 1e-3);

    observe(scene, step * step, std::nullopt);
    const IcpResult second = icp.track(current, model, first.T_prev_camera);
    EXPECT_EQ(second.status, TrackingStatus::Implausible);
    EXPECT_TRUE(second.T_prev_camera.isApprox(first.T_prev_camera, 0.));
}

// The same inputs give bitwise the same result from a new Icp and from one that has tracked another
// frame since: Icp carries nothing from one frame to the next. From the identity, too, where a
// hidden constant-velocity model would start at the motion of the frame before.
TEST_F(IcpTest, TrackingIsBitwiseDeterministicAndStateless)
{
    const synthetic::Scene scene = synthetic::defaultScene();
    predictModel(scene);
    const Eigen::Isometry3d frame = motions().back().T_prev_camera;
    const Eigen::Isometry3d otherFrame = motions().front().T_prev_camera;
    const std::vector<Motion> guesses{{"identity", Eigen::Isometry3d::Identity()},
                                      {"1 cm and 1 deg", motion(Eigen::Vector3d::UnitZ(), 1., {0.01, 0., 0.})}};
    for (const Motion& guess : guesses) {
        SCOPED_TRACE("guess: " + guess.name);
        observe(scene, frame, 5);
        Icp newIcp(env.context, env.queue, env.icp, intrinsics, {});
        const IcpResult expected = newIcp.track(current, model, guess.T_prev_camera);
        ASSERT_EQ(expected.status, TrackingStatus::Ok);

        Icp icp(env.context, env.queue, env.icp, intrinsics, {});
        observe(scene, otherFrame, 6);
        ASSERT_EQ(icp.track(current, model, Eigen::Isometry3d::Identity()).status, TrackingStatus::Ok);
        observe(scene, frame, 5);
        const IcpResult afterOtherFrame = icp.track(current, model, guess.T_prev_camera);
        const IcpResult again = icp.track(current, model, guess.T_prev_camera);
        for (const IcpResult* result : {&afterOtherFrame, &again}) {
            EXPECT_EQ(result->status, expected.status);
            const Eigen::Isometry3d& pose = result->T_prev_camera;
            EXPECT_EQ(std::memcmp(pose.data(), expected.T_prev_camera.data(), sizeof(Eigen::Matrix4d)), 0);
            EXPECT_EQ(result->statistics.rmse, expected.statistics.rmse);
            EXPECT_EQ(result->statistics.iterations, expected.statistics.iterations);
        }
    }
}

// A frame whose tracking fails on level 0, after levels 2 and 1 have moved the pose, has the initial
// guess as its result, not the moved pose: the model has a surface on the coarser levels only.
TEST_F(IcpTest, FailureOnLevel0ReturnsTheGuess)
{
    const synthetic::Scene scene = synthetic::defaultScene();
    predictModel(scene);
    upload(env.queue, model.level(0), HostMaps(intrinsics.width, intrinsics.height));
    observe(scene, motions().front().T_prev_camera, std::nullopt);
    Icp icp(env.context, env.queue, env.icp, intrinsics, {});
    const Eigen::Isometry3d guess = motion(Eigen::Vector3d::UnitZ(), 1., {0.01, 0., 0.});
    const IcpResult result = icp.track(current, model, guess);
    EXPECT_EQ(result.status, TrackingStatus::NotEnoughCorrespondences);
    EXPECT_GT(result.statistics.iterations[1], 0);
    EXPECT_EQ(result.statistics.iterations[0], 1);
    EXPECT_EQ(std::memcmp(result.T_prev_camera.data(), guess.data(), sizeof(Eigen::Matrix4d)), 0);
}

// Only the last update on level 0 decides about converged. With a single iteration on level 0, level 1
// ends early on the 5 cm motion, but the one update of level 0 does not reach the criterion.
TEST_F(IcpTest, OnlyLevel0SetsConverged)
{
    const synthetic::Scene scene = synthetic::defaultScene();
    predictModel(scene);
    observe(scene, motions().front().T_prev_camera, std::nullopt);
    IcpSettings settings;
    settings.iterations = {1, 5, 4};
    Icp icp(env.context, env.queue, env.icp, intrinsics, settings);
    const IcpResult result = icp.track(current, model, Eigen::Isometry3d::Identity());
    ASSERT_EQ(result.status, TrackingStatus::Ok);
    EXPECT_EQ(result.statistics.iterations[0], 1);
    EXPECT_LT(result.statistics.iterations[1], settings.iterations[1]);
    EXPECT_FALSE(result.statistics.converged);
}

} // namespace
} // namespace kinfu::test
