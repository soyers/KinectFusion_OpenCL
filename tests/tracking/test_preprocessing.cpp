// Preprocessing kernels against the CPU reference and against explicit expectations. Every stage
// is compared on the device output of the previous stage, so that differences do not propagate.
// The input is the depth of an InputFrame, whose conversion test_components.cpp tests, and the
// model's level 0 the maps of a raycast.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "kinfu/gpu/buffer.hpp"
#include "kinfu/gpu/error.hpp"
#include "kinfu/input_frame.hpp"
#include "kinfu/preprocessing.hpp"
#include "kinfu/raycaster.hpp"
#include "kinfu/tsdf_volume.hpp"
#include "reference.hpp"
#include "rendered_scenes.hpp"
#include "tracking_environment.hpp"

namespace kinfu::test {
namespace {

// Planar z components, i.e. the depth of a vertex map.
std::span<const float> depthOf(const HostMaps& maps)
{
    return std::span<const float>(maps.vertices).subspan(2 * maps.pixels(), maps.pixels());
}

// Same invalid (NaN) entries, valid ones within tolerance.
void expectNear(std::span<const float> actual, std::span<const float> expected, float tolerance, const char* what)
{
    ASSERT_EQ(actual.size(), expected.size());
    int mismatches = 0;
    for (std::size_t i = 0; i < actual.size() && mismatches < 10; ++i) {
        const bool same =
            std::isnan(expected[i]) ? std::isnan(actual[i]) : std::abs(actual[i] - expected[i]) <= tolerance;
        if (!same) {
            ADD_FAILURE() << what << " differs at " << i << ": " << actual[i] << " instead of " << expected[i];
            ++mismatches;
        }
    }
}

void expectNear(const HostMaps& actual, const HostMaps& expected, float vertexTolerance, float normalTolerance)
{
    expectNear(actual.vertices, expected.vertices, vertexTolerance, "vertex");
    expectNear(actual.normals, expected.normals, normalTolerance, "normal");
}

std::size_t countValid(std::span<const float> values)
{
    std::size_t count = 0;
    for (const float value : values)
        count += std::isnan(value) ? 0 : 1;
    return count;
}

class PreprocessingTest : public ::testing::Test {
protected:
    // Noisy depth of the default scene at full TUM resolution.
    PreprocessingTest()
    {
        const std::vector<std::uint16_t> raw = rawDepth(synthetic::withSensorNoise(
            synthetic::render(synthetic::defaultScene(), synthetic::Intrinsics::tum(), synthetic::trajectory(2)[0])
                .depth,
            17));
        input.upload(tumDepthFrame(raw, intrinsics));
        preprocessing.computeCurrent(input.depth(), current);
    }

    const TrackingEnvironment& env = trackingEnvironment();
    const Intrinsics intrinsics = toKinfu(synthetic::Intrinsics::tum());
    InputFrame input = makeInputFrame(intrinsics, DepthRange{});
    Preprocessing preprocessing{env.context, env.queue, env.preprocessing, intrinsics};
    VertexNormalPyramid current{env.context, intrinsics};
};

// Float exp and float sums over 169 samples: about 1e-6 relative.
TEST_F(PreprocessingTest, BilateralFilterMatchesReference)
{
    const std::vector<float> depth = gpu::download<float>(env.queue, input.depth());
    const std::vector<float> expected = reference::bilateralFilter(depth, intrinsics.width, intrinsics.height);
    expectNear(depthOf(download(env.queue, current.level(0))), expected, 1e-5f, "filtered depth");
}

TEST_F(PreprocessingTest, DepthPyramidMatchesReference)
{
    for (int l = 1; l < kPyramidLevels; ++l) {
        const HostMaps fine = download(env.queue, current.level(l - 1));
        const std::vector<float> expected = reference::downsampleDepth(depthOf(fine), fine.width, fine.height);
        expectNear(depthOf(download(env.queue, current.level(l))), expected, 1e-5f, "pyramid depth");
    }
}

// Normals from float central differences of float vertices: about 1e-5.
TEST_F(PreprocessingTest, VertexAndNormalMapsMatchReference)
{
    for (int l = 0; l < kPyramidLevels; ++l) {
        const HostMaps maps = download(env.queue, current.level(l));
        expectNear(maps, reference::vertexNormalMaps(depthOf(maps), intrinsics.level(l)), 1e-5f, 1e-4f);
        // Sanity: most of the scene keeps its normals, but not all (sphere silhouettes).
        const std::size_t normals = countValid(std::span<const float>(maps.normals).first(maps.pixels()));
        EXPECT_GT(normals, maps.pixels() * 8 / 10) << "level " << l;
        EXPECT_LT(normals, maps.pixels()) << "level " << l;
    }
}

TEST_F(PreprocessingTest, ModelPyramidMatchesReference)
{
    const synthetic::Rendering rendering =
        synthetic::render(synthetic::defaultScene(), synthetic::Intrinsics::tum(), synthetic::trajectory(2)[1]);
    HostMaps level0 = modelMaps(rendering, intrinsics);
    // Raycasts leave normals undefined next to unobserved space: such centres stay invalid.
    for (std::size_t i = 0; i < level0.pixels(); i += 7)
        level0.setNormal(i, Eigen::Vector3f::Constant(std::nanf("")));
    VertexNormalPyramid model(env.context, intrinsics);
    upload(env.queue, model.level(0), level0);
    preprocessing.computeModel(model);
    for (int l = 1; l < kPyramidLevels; ++l)
        expectNear(download(env.queue, model.level(l)),
                   reference::downsampleModel(download(env.queue, model.level(l - 1))), 1e-5f, 1e-5f);
}

// The tests above at a size that is no multiple of the 16 x 8 work-group of the image kernels on any
// level (203 x 151, 101 x 75 and 50 x 37 pixels): the work-groups at the right and bottom border are
// partial, and their work-items outside the image still load the tile of the bilateral filter and
// reach its barrier.
TEST(Preprocessing, MatchesTheReferenceWithPartialWorkGroups)
{
    const TrackingEnvironment& env = trackingEnvironment();
    const synthetic::Intrinsics camera{172.4f, 172.2f, 101.f, 75.f, 203, 151};
    const Intrinsics intrinsics = toKinfu(camera);
    InputFrame input = makeInputFrame(intrinsics, DepthRange{});
    Preprocessing preprocessing{env.context, env.queue, env.preprocessing, intrinsics};
    VertexNormalPyramid current{env.context, intrinsics};
    const std::vector<std::uint16_t> raw = rawDepth(synthetic::withSensorNoise(
        synthetic::render(synthetic::defaultScene(), camera, synthetic::trajectory(2)[0]).depth, 17));
    input.upload(tumDepthFrame(raw, intrinsics));
    preprocessing.computeCurrent(input.depth(), current);

    const std::vector<float> depth = gpu::download<float>(env.queue, input.depth());
    expectNear(depthOf(download(env.queue, current.level(0))),
               reference::bilateralFilter(depth, intrinsics.width, intrinsics.height), 1e-5f, "filtered depth");
    for (int l = 1; l < kPyramidLevels; ++l) {
        const HostMaps fine = download(env.queue, current.level(l - 1));
        expectNear(depthOf(download(env.queue, current.level(l))),
                   reference::downsampleDepth(depthOf(fine), fine.width, fine.height), 1e-5f, "pyramid depth");
    }
    for (int l = 0; l < kPyramidLevels; ++l) {
        const HostMaps maps = download(env.queue, current.level(l));
        expectNear(maps, reference::vertexNormalMaps(depthOf(maps), intrinsics.level(l)), 1e-5f, 1e-4f);
        EXPECT_GT(countValid(std::span<const float>(maps.normals).first(maps.pixels())), maps.pixels() / 2)
            << "level " << l;
    }

    VertexNormalPyramid model(env.context, intrinsics);
    upload(env.queue, model.level(0),
           modelMaps(synthetic::render(synthetic::defaultScene(), camera, synthetic::trajectory(2)[1]), intrinsics));
    preprocessing.computeModel(model);
    for (int l = 1; l < kPyramidLevels; ++l)
        expectNear(download(env.queue, model.level(l)),
                   reference::downsampleModel(download(env.queue, model.level(l - 1))), 1e-5f, 1e-5f);
}

// Small synthetic images with explicit expectations.
class PreprocessingPatternTest : public ::testing::Test {
protected:
    // 64 x 48 camera with fx = 50 px and fy = 25 px: one-pixel depth differences up to
    // z tan(80 deg) / f + 3 * 2.85e-3 z^2 keep their normals, with f = fx between horizontal and
    // f = fy between vertical neighbours. On level 0 at 1 m that is 0.122 m horizontally and
    // 0.235 m vertically; level 1 halves f (0.235 m and 0.462 m at 1 m).
    PreprocessingPatternTest() : PreprocessingPatternTest({50.f, 25.f, 31.5f, 23.5f, 64, 48}) {}
    explicit PreprocessingPatternTest(const Intrinsics& camera) : intrinsics(camera) {}

    const TrackingEnvironment& env = trackingEnvironment();
    const Intrinsics intrinsics;
    InputFrame input = makeInputFrame(intrinsics, DepthRange{0.01f, 10.f});
    Preprocessing preprocessing{env.context, env.queue, env.preprocessing, intrinsics};
    VertexNormalPyramid current{env.context, intrinsics};

    std::vector<std::uint16_t> image(const auto& depthAt) const
    {
        std::vector<std::uint16_t> raw;
        for (int y = 0; y < intrinsics.height; ++y)
            for (int x = 0; x < intrinsics.width; ++x)
                raw.push_back(static_cast<std::uint16_t>(std::lround(depthAt(x, y) * kTumDepthScale)));
        return raw;
    }

    // Preprocesses the raw TUM depth image raw as the current frame.
    void computeCurrent(const std::vector<std::uint16_t>& raw)
    {
        input.upload(tumDepthFrame(raw, intrinsics));
        preprocessing.computeCurrent(input.depth(), current);
    }

    // Expects valid normals on the given level exactly where expectedValid(x, y) holds, and
    // vertices and normals as the reference computes them.
    void expectValidNormals(int level, const auto& expectedValid) const
    {
        const HostMaps maps = download(env.queue, current.level(level));
        for (int y = 0; y < maps.height; ++y) {
            for (int x = 0; x < maps.width; ++x) {
                const Eigen::Vector3f n = maps.normal(static_cast<std::size_t>(y * maps.width + x));
                EXPECT_EQ(!std::isnan(n.x()), expectedValid(x, y)) << "level " << level << " at " << x << ", " << y;
            }
        }
        expectNear(maps, reference::vertexNormalMaps(depthOf(maps), intrinsics.level(level)), 1e-5f, 1e-4f);
    }
};

TEST_F(PreprocessingPatternTest, BilateralFilterKeepsEdgesAndInvalidPixels)
{
    // A 0.5 m step has a range weight of exp(-0.5^2 / (2 * 0.03^2)), below the float range, so
    // every output is a weighted mean of equal values: exact up to the rounding of the float sums.
    std::vector<std::uint16_t> raw = image([](int x, int) { return x < 32 ? 1.f : 1.5f; });
    raw[20 * 64 + 10] = 0;
    computeCurrent(raw);
    const HostMaps maps = download(env.queue, current.level(0));
    const std::span<const float> filtered = depthOf(maps);
    for (int y = 0; y < intrinsics.height; ++y) {
        for (int x = 0; x < intrinsics.width; ++x) {
            const auto i = static_cast<std::size_t>(y * intrinsics.width + x);
            if (y == 20 && x == 10)
                EXPECT_TRUE(std::isnan(filtered[i]));
            else
                EXPECT_NEAR(filtered[i], x < 32 ? 1.f : 1.5f, 4e-6) << x << ", " << y;
        }
    }
}

// Pixel (x, y) of level 1 is centred on pixel (2x, 2y) of level 0: a linear depth ramp is
// sampled there exactly, where averaging 2 x 2 blocks would sample (2x + 0.5, 2y + 0.5). Only
// where the 5 x 5 pyramid window and the 13 x 13 bilateral windows behind it are symmetric, i.e.
// 2x - 2 - 6 >= 0 and 2x + 2 + 6 < 64; near the borders the clipped windows shift the mean.
TEST_F(PreprocessingPatternTest, PyramidSamplesCentres)
{
    const auto ramp = [](double x, double y) { return 1. + 0.004 * x + 0.002 * y; };
    computeCurrent(image([&](int x, int y) { return static_cast<float>(ramp(x, y)); }));
    const HostMaps level1 = download(env.queue, current.level(1));
    for (int y = 4; y < level1.height - 4; ++y)
        for (int x = 4; x < level1.width - 4; ++x)
            EXPECT_NEAR(depthOf(level1)[static_cast<std::size_t>(y * level1.width + x)], ramp(2 * x, 2 * y), 2e-4)
                << x << ", " << y;
}

// Top half at 1.0 m with a 0.2 m step to the right half, bottom half at 2.5 m with the same
// step. On level 0 the step is a discontinuity at 1 m (limit 0.148 m at 1.2 m) but not at
// 2.5 m (limit 0.337 m); on level 1 it is none at 1 m either (limit 0.235 m). The 1.5 m step
// between the halves exceeds every vertical limit (0.675 m at 2.7 m on level 0, 1.29 m on level 1).
TEST_F(PreprocessingPatternTest, NormalsAreRejectedAcrossDiscontinuities)
{
    computeCurrent(image([](int x, int y) { return (y < 24 ? 1.f : 2.5f) + (x < 32 ? 0.f : 0.2f); }));
    // Level 0: border, the rows around the 1.5 m step and the top step columns are invalid.
    expectValidNormals(0, [](int x, int y) {
        const bool border = x == 0 || y == 0 || x == 63 || y == 47;
        return !border && y != 23 && y != 24 && !(y < 24 && (x == 31 || x == 32));
    });
    expectValidNormals(1, [](int x, int y) {
        const bool border = x == 0 || y == 0 || x == 31 || y == 23;
        return !border && y != 11 && y != 12;
    });
    // Flat regions have the fronto-parallel normal.
    const HostMaps level0 = download(env.queue, current.level(0));
    EXPECT_LT((level0.normal(10 * 64 + 10) - Eigen::Vector3f::UnitZ()).norm(), 1e-6f);
    EXPECT_LT((level0.normal(40 * 64 + 50) - Eigen::Vector3f::UnitZ()).norm(), 1e-6f);
}

// Steps of 0.18 m to the right half and to the bottom half: 1.0, 1.18, 1.18 and 1.36 m in the
// four quadrants. On level 0 the horizontal steps exceed the horizontal limit at every depth
// involved (0.122 m at 1 m, 0.170 m at 1.36 m) and the vertical ones stay below the vertical
// limit (0.235 m at 1 m), so only the columns at the horizontal step lose their normals. Swapping
// the axes or using one focal length for both would change that pattern.
TEST_F(PreprocessingPatternTest, DiscontinuitiesUseTheFocalLengthOfTheirAxis)
{
    computeCurrent(image([](int x, int y) { return 1.f + (x < 32 ? 0.f : 0.18f) + (y < 24 ? 0.f : 0.18f); }));
    expectValidNormals(0, [](int x, int y) {
        const bool border = x == 0 || y == 0 || x == 63 || y == 47;
        return !border && x != 31 && x != 32;
    });
}

// The 64 x 48 pixels around the centre of a Kinect image (fx = fy = 525 px), far from the camera, where
// three disparity quantization steps explain larger depth steps than the slope of a surface: at 4 m a
// surface inclined by 80 deg steps by 0.043 m from one pixel to the next, and the quantization adds
// 0.137 m, together 0.180 m (0.188 m at 4.1 m, 0.200 m at 4.25 m).
class KinectPatternTest : public PreprocessingPatternTest {
protected:
    KinectPatternTest() : PreprocessingPatternTest({525.f, 525.f, 31.5f, 23.5f, 64, 48}) {}
};

// Columns alternating between 4 m and 4 m + step. Steps of 0.1 m exceed the slope term alone, but not
// the slope and the quantization together, so every normal is kept; steps of 0.25 m exceed both, so
// none is. The bilateral filter keeps the steps: a neighbour 0.1 m away has a range weight of
// exp(-0.1^2 / (2 * 0.03^2)) = 0.004, which changes a step by less than 1 mm.
TEST_F(KinectPatternTest, NormalsAreKeptAcrossStepsThatTheQuantizationExplains)
{
    for (const float step : {0.1f, 0.25f}) {
        SCOPED_TRACE(::testing::Message() << "steps of " << step << " m");
        computeCurrent(image([step](int x, int) { return 4.f + (x % 2 == 0 ? 0.f : step); }));
        expectValidNormals(0, [step](int x, int y) {
            const bool border = x == 0 || y == 0 || x == 63 || y == 47;
            return !border && step < 0.2f;
        });
    }
}

// The model pyramid on the maps of the raycast: its level 0 is the raycaster's vertex and normal
// maps themselves, not a copy, so the coarser levels follow every raycast. The scene of
// synthetic_scene.hpp is fused from three views of a downscaled Kinect into a volume around it, as
// in the pipeline tests.
TEST(ModelPyramid, AdoptsTheMapsOfTheRaycastAsLevel0)
{
    const TrackingEnvironment& env = trackingEnvironment();
    const synthetic::Intrinsics camera = synthetic::Intrinsics::tum().scaled(2);
    const Intrinsics intrinsics = toKinfu(camera);
    const std::vector<Eigen::Matrix4f> poses = synthetic::trajectory(3);
    TsdfVolume volume = makeTsdfVolume({128, 2.f, 0.05f, 0.05f, 64.f});
    InputFrame input = makeInputFrame(intrinsics, DepthRange{.max = 5.f});
    for (const Eigen::Matrix4f& pose : poses) {
        const std::vector<std::uint16_t> raw =
            rawDepth(synthetic::render(synthetic::defaultScene(), camera, pose).depth);
        input.upload(tumDepthFrame(raw, intrinsics));
        volume.integrate(input.depth(), input.colors(), intrinsics, toIsometry(pose));
    }
    Raycaster raycaster = makeRaycaster(intrinsics);
    VertexNormalPyramid model(env.context, intrinsics, raycaster.vertices(), raycaster.normals());
    EXPECT_EQ(model.level(0).vertices.get(), raycaster.vertices().get());
    EXPECT_EQ(model.level(0).normals.get(), raycaster.normals().get());
    EXPECT_TRUE(model.fits(intrinsics));

    Preprocessing preprocessing{env.context, env.queue, env.preprocessing, intrinsics};
    std::vector<float> previousLevel1;
    for (const std::size_t frame : {0u, 2u}) {
        SCOPED_TRACE("raycast from view " + std::to_string(frame));
        raycaster.raycast(volume, toIsometry(poses[frame]));
        preprocessing.computeModel(model);
        // Level 0 holds this raycast: many pixels see the surface with a normal.
        const HostMaps level0 = download(env.queue, model.level(0));
        EXPECT_GT(countValid(std::span<const float>(level0.normals).first(level0.pixels())), level0.pixels() / 4);
        for (int l = 1; l < kPyramidLevels; ++l)
            expectNear(download(env.queue, model.level(l)),
                       reference::downsampleModel(download(env.queue, model.level(l - 1))), 1e-5f, 1e-5f);
        // The coarser levels follow the raycast (bitwise: the maps contain NaN).
        const HostMaps level1 = download(env.queue, model.level(1));
        if (!previousLevel1.empty()) {
            EXPECT_NE(std::memcmp(level1.vertices.data(), previousLevel1.data(), sizeof(float) * previousLevel1.size()),
                      0);
        }
        previousLevel1 = level1.vertices;
    }

    // Maps of another size
    const Raycaster smaller = makeRaycaster(toKinfu(synthetic::Intrinsics::tum().scaled(4)));
    EXPECT_THROW(VertexNormalPyramid(env.context, intrinsics, smaller.vertices(), raycaster.normals()),
                 std::invalid_argument);
    EXPECT_THROW(VertexNormalPyramid(env.context, intrinsics, raycaster.vertices(), raycaster.depth()),
                 std::invalid_argument);
}

// Like the components of the pipeline, the preprocessing checks its arguments.
TEST(Preprocessing, ChecksItsArguments)
{
    const TrackingEnvironment& env = trackingEnvironment();
    const Intrinsics intrinsics{50.f, 25.f, 31.5f, 23.5f, 64, 48};
    const auto makePreprocessing = [&](const cl::Program& program, const Intrinsics& camera) {
        return Preprocessing(env.context, env.queue, program, camera);
    };
    try {
        static_cast<void>(makePreprocessing(env.icp, intrinsics));
        FAIL() << "the preprocessing accepted the program of the ICP";
    } catch (const gpu::Error& error) {
        EXPECT_EQ(error.code(), CL_INVALID_KERNEL_NAME);
        EXPECT_EQ(std::string(error.what()).rfind("setting up the preprocessing: clCreateKernel failed", 0), 0u)
            << error.what();
    }
    EXPECT_THROW(static_cast<void>(makePreprocessing(env.preprocessing, Intrinsics{0.f, 25.f, 31.5f, 23.5f, 64, 48})),
                 std::invalid_argument);
    // The smallest image of the pyramid has 1 x 1 pixels on level kPyramidLevels - 1
    EXPECT_THROW(static_cast<void>(makePreprocessing(env.preprocessing, Intrinsics{50.f, 25.f, 1.5f, 1.f, 4, 3})),
                 std::invalid_argument);
    EXPECT_NO_THROW(static_cast<void>(makePreprocessing(env.preprocessing, Intrinsics{50.f, 25.f, 1.5f, 1.5f, 4, 4})));

    Preprocessing preprocessing = makePreprocessing(env.preprocessing, intrinsics);
    const Intrinsics narrower{50.f, 25.f, 31.5f, 23.5f, 60, 48};
    VertexNormalPyramid fitting(env.context, intrinsics);
    VertexNormalPyramid other(env.context, narrower);
    const cl::Buffer depth =
        gpu::createBuffer(env.context, CL_MEM_READ_WRITE, sizeof(float) * 64 * 48, "the depth of the test");
    const cl::Buffer narrowerDepth =
        gpu::createBuffer(env.context, CL_MEM_READ_WRITE, sizeof(float) * 60 * 48, "the depth of the test");
    EXPECT_THROW(preprocessing.computeCurrent(narrowerDepth, fitting), std::invalid_argument);
    EXPECT_THROW(preprocessing.computeCurrent(depth, other), std::invalid_argument);
    EXPECT_THROW(preprocessing.computeModel(other), std::invalid_argument);
}

} // namespace
} // namespace kinfu::test
