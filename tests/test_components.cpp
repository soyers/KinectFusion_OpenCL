// Tests of the components of the reconstruction and their kernels. They run on any OpenCL 1.2
// device, in CI on PoCL (CPU).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <Eigen/Dense>
#include <gtest/gtest.h>

#include "camera.hpp"
#include "kinfu/gpu/buffer.hpp"
#include "kinfu/gpu/error.hpp"
#include "kinfu/icp.hpp"
#include "kinfu/preprocessing.hpp"
#include "kinfu/vertex_normal_pyramid.hpp"
#include "test_common.hpp"

namespace kinfu::test {

namespace {
const float kNaN = std::numeric_limits<float>::quiet_NaN();
const float kInfinity = std::numeric_limits<float>::infinity();

Intrinsics camera(float f, float cx, float cy, int width, int height)
{
    return {f, f, cx, cy, width, height};
}

struct Vec3 {
    float x, y, z;
};

Vec3 at(const std::vector<float>& planes, size_t pixel, size_t nPixels)
{
    return {planes[pixel], planes[pixel + nPixels], planes[pixel + 2 * nPixels]};
}

// A device buffer with the given content
cl::Buffer bufferOf(const std::vector<float>& values)
{
    const cl::Buffer buffer =
        gpu::createBuffer(testContext(), CL_MEM_READ_WRITE, sizeof(float) * values.size(), "test data");
    gpu::upload(testQueue(), buffer, std::span<const float>(values));
    return buffer;
}

std::vector<float> downloaded(const cl::Buffer& buffer)
{
    return gpu::download<float>(testQueue(), buffer);
}

float voxelZ(int idx, int res, float size)
{
    return idx * (size / res) - size / 2;
}

// The message of the exception of type E that f throws, empty if it throws none
template <typename E, typename F>
std::string messageOf(F f)
{
    try {
        f();
    } catch (const E& error) {
        return error.what();
    }
    return {};
}
} // namespace

// A copy of a component would share the device buffers of the original: integrating into a copy of
// a volume would change the volume
template <typename Component>
constexpr bool movableButNotCopyable = std::is_move_constructible_v<Component> &&
                                       std::is_move_assignable_v<Component> &&
                                       !std::is_copy_constructible_v<Component> &&
                                       !std::is_copy_assignable_v<Component>;

TEST(Components, CanBeMovedButNotCopied)
{
    static_assert(movableButNotCopyable<InputFrame>);
    static_assert(movableButNotCopyable<SurfaceMeasurement>);
    static_assert(movableButNotCopyable<TsdfVolume>);
    static_assert(movableButNotCopyable<Raycaster>);
    static_assert(movableButNotCopyable<VertexNormalPyramid>);
    static_assert(movableButNotCopyable<Preprocessing>);
    static_assert(movableButNotCopyable<Icp>);
    static_assert(movableButNotCopyable<Pipeline>);
}

TEST(Components, NeedTheProgramsOfTheirKernels)
{
    const TsdfSettings settings{8, 2.f, 0.1f, 0.1f, 128.f};
    try {
        const TsdfVolume volume(testContext(), testQueue(), openclEnvironment().programs.raycaster, settings);
        FAIL() << "the TSDF volume accepted the program of the raycaster";
    } catch (const gpu::Error& error) {
        EXPECT_EQ(error.code(), CL_INVALID_KERNEL_NAME);
        EXPECT_EQ(std::string(error.what()).rfind("setting up the TSDF volume: clCreateKernel failed", 0), 0u)
            << error.what();
    }
    EXPECT_THROW(Raycaster(testContext(), testQueue(), openclEnvironment().programs.surfaceMeasurement,
                           camera(10.f, 4.f, 3.f, 8, 6)),
                 gpu::Error);
    EXPECT_THROW(SurfaceMeasurement(testContext(), testQueue(), openclEnvironment().programs.tsdfVolume,
                                    camera(10.f, 4.f, 3.f, 8, 6), 0.3f),
                 gpu::Error);
    EXPECT_THROW(InputFrame(testContext(), testQueue(), openclEnvironment().programs.raycaster,
                            camera(10.f, 4.f, 3.f, 8, 6), DepthRange{}),
                 gpu::Error);
}

TEST(Components, RejectInvalidSettings)
{
    const Intrinsics valid = camera(10.f, 4.f, 3.f, 8, 6);
    EXPECT_THROW(makeInputFrame(camera(10.f, 4.f, 3.f, 0, 6), {}), std::invalid_argument);
    EXPECT_THROW(makeInputFrame(valid, {.max = 0.f}), std::invalid_argument);
    EXPECT_THROW(makeInputFrame(valid, {.max = kNaN}), std::invalid_argument);
    EXPECT_THROW(makeInputFrame(valid, {.min = -0.1f}), std::invalid_argument);
    EXPECT_THROW(makeInputFrame(valid, {.min = 3.f, .max = 3.f}), std::invalid_argument);
    EXPECT_THROW(makeInputFrame(valid, {.max = kInfinity}), std::invalid_argument);
    EXPECT_THROW(makeSurfaceMeasurement(camera(0.f, 4.f, 3.f, 8, 6), 0.3f), std::invalid_argument);
    EXPECT_THROW(makeSurfaceMeasurement(valid, kNaN), std::invalid_argument);
    EXPECT_THROW(makeSurfaceMeasurement(valid, 0.f), std::invalid_argument);
    EXPECT_THROW(makeSurfaceMeasurement(valid, kInfinity), std::invalid_argument);
    EXPECT_THROW(makeRaycaster(camera(10.f, 4.f, 3.f, 8, -6)), std::invalid_argument);
    // An infinite focal length or principal point would make every pixel ray NaN
    EXPECT_EQ(messageOf<std::invalid_argument>([] { (void)makeRaycaster(camera(kInfinity, 4.f, 3.f, 8, 6)); }),
              "Intrinsics: the focal lengths must be positive and finite");
    EXPECT_EQ(messageOf<std::invalid_argument>([] { (void)makeRaycaster({10.f, kInfinity, 4.f, 3.f, 8, 6}); }),
              "Intrinsics: the focal lengths must be positive and finite");
    EXPECT_EQ(messageOf<std::invalid_argument>([] { (void)makeRaycaster(camera(10.f, kNaN, 3.f, 8, 6)); }),
              "Intrinsics: the principal point must be finite");
    EXPECT_EQ(messageOf<std::invalid_argument>([] { (void)makeRaycaster(camera(10.f, 4.f, -kInfinity, 8, 6)); }),
              "Intrinsics: the principal point must be finite");
    // The kernels index the planar maps, 3 values per pixel, with 32-bit integers
    EXPECT_EQ(messageOf<std::invalid_argument>([] { (void)makeRaycaster(camera(10.f, 4.f, 3.f, 1431655766, 1)); }),
              "Intrinsics: the image must not have more than 1431655765 pixels");
    EXPECT_THROW(makeSurfaceMeasurement(camera(10.f, 4.f, 3.f, 65536, 65536), 0.3f), std::invalid_argument);
    EXPECT_NO_THROW(validated(camera(10.f, 4.f, 3.f, 1431655765, 1)));

    // The kernels index the voxels with 32-bit integers
    EXPECT_THROW(makeTsdfVolume({0, 2.f, 0.1f, 0.1f, 128.f}), std::invalid_argument);
    EXPECT_THROW(makeTsdfVolume({1025, 2.f, 0.1f, 0.1f, 128.f}), std::invalid_argument);
    EXPECT_THROW(makeTsdfVolume({8, 0.f, 0.1f, 0.1f, 128.f}), std::invalid_argument);
    EXPECT_THROW(makeTsdfVolume({8, 2.f, 0.f, 0.1f, 128.f}), std::invalid_argument);
    EXPECT_THROW(makeTsdfVolume({8, 2.f, 0.1f, kNaN, 128.f}), std::invalid_argument);
    EXPECT_THROW(makeTsdfVolume({8, 2.f, 0.1f, 0.1f, 0.f}), std::invalid_argument);
    EXPECT_THROW(makeTsdfVolume({8, kInfinity, 0.1f, 0.1f, 128.f}), std::invalid_argument);
    EXPECT_THROW(makeTsdfVolume({8, 2.f, kInfinity, 0.1f, 128.f}), std::invalid_argument);
    EXPECT_THROW(makeTsdfVolume({8, 2.f, 0.1f, kInfinity, 128.f}), std::invalid_argument);
    EXPECT_THROW(makeTsdfVolume({8, 2.f, 0.1f, 0.1f, kInfinity}), std::invalid_argument);
}

TEST(Components, RejectImagesOfAnotherSize)
{
    const Intrinsics intrinsics = camera(10.f, 4.f, 3.f, 8, 6);
    const cl::Buffer depth = bufferOf(std::vector<float>(8 * 6, 1.f));
    const cl::Buffer colors = bufferOf(std::vector<float>(3 * 8 * 6, 0.5f));
    const cl::Buffer small = bufferOf(std::vector<float>(8 * 5, 1.f));

    InputFrame input = makeInputFrame(intrinsics, {});
    const std::vector<std::uint16_t> raw(8 * 6, 5000);
    const std::vector<std::uint8_t> bgr(3 * 8 * 6, 128);
    EXPECT_EQ(messageOf<std::invalid_argument>([&] { input.upload({raw, 5000.f, bgr, 6, 8}); }),
              "InputFrame: the frame has 6 x 8 pixels instead of 8 x 6");
    EXPECT_THROW(input.upload({std::span(raw).first(8 * 5), 5000.f, bgr, 8, 6}), std::invalid_argument);
    EXPECT_THROW(input.upload({raw, 5000.f, std::span(bgr).first(8 * 6), 8, 6}), std::invalid_argument);
    EXPECT_THROW(input.upload({raw, 0.f, bgr, 8, 6}), std::invalid_argument);
    EXPECT_THROW(input.upload({raw, kInfinity, bgr, 8, 6}), std::invalid_argument);
    EXPECT_NO_THROW(input.upload({raw, 5000.f, bgr, 8, 6}));

    SurfaceMeasurement measurement = makeSurfaceMeasurement(intrinsics, 0.3f);
    const std::string message = messageOf<std::invalid_argument>([&] { measurement.compute(small); });
    EXPECT_EQ(message, "the depth image has 160 bytes instead of 192");

    TsdfVolume volume = makeTsdfVolume({8, 2.f, 0.1f, 0.1f, 128.f});
    EXPECT_THROW(volume.integrate(small, colors, intrinsics, Eigen::Isometry3d::Identity()), std::invalid_argument);
    EXPECT_THROW(volume.integrate(depth, depth, intrinsics, Eigen::Isometry3d::Identity()), std::invalid_argument);
    EXPECT_NO_THROW(volume.integrate(depth, colors, intrinsics, Eigen::Isometry3d::Identity()));
}

TEST(InputFrame, ConvertsRawDepthToMetresAndInvalidatesLikeIsValidDepth)
{
    // Not a multiple of the work-group size. 1024 units per metre rather than the 5000 of the TUM
    // sequences, so that a conversion that ignores the scale of the frame fails, and the metres are
    // exact.
    const int w = 8, h = 6;
    const float depthScale = 1024.f;
    const DepthRange depthRange{10.f / depthScale, 3.f};
    std::vector<std::uint16_t> raw(w * h);
    for (size_t i = 0; i < raw.size(); ++i)
        raw[i] = static_cast<std::uint16_t>(997 * i); // up to 45.8 m
    raw[1] = 10;   // the minimum, too close
    raw[2] = 11;
    raw[3] = 3072; // the truncation
    raw[4] = 3073; // beyond the truncation

    InputFrame input = makeInputFrame(camera(10.f, 4.f, 3.f, w, h), depthRange);
    input.upload({raw, depthScale, {}, w, h});
    const std::vector<float> depth = downloaded(input.depth());

    EXPECT_TRUE(std::isnan(depth[0])) << "no measurement";
    EXPECT_TRUE(std::isnan(depth[1]));
    EXPECT_EQ(depth[2], 11.f / 1024.f);
    EXPECT_EQ(depth[3], 3.f);
    EXPECT_TRUE(std::isnan(depth[4]));
    // The same arithmetic as on the host, so that the conversion does not change the results
    for (size_t i = 0; i < raw.size(); ++i) {
        const float metres = static_cast<float>(raw[i]) * (1.f / depthScale);
        if (depthRange.contains(metres))
            EXPECT_EQ(depth[i], metres) << i;
        else
            EXPECT_TRUE(std::isnan(depth[i])) << i;
    }
}

// At the scale of the TUM sequences, whose reciprocal is not exact in float, every raw value in a
// frame of their size, which takes many work-groups: the same arithmetic as on the host, also at
// the bounds of the depth range.
TEST(InputFrame, ConvertsEveryRawValueAtTheScaleOfTheTumSequences)
{
    const int w = 640, h = 480;
    const float depthScale = 5000.f;
    const DepthRange depthRange{0.01f, 10.f};
    std::vector<std::uint16_t> raw(w * h);
    for (size_t i = 0; i < raw.size(); ++i)
        raw[i] = static_cast<std::uint16_t>(i % 65536); // up to 13.1 m

    InputFrame input = makeInputFrame(camera(525.f, 319.5f, 239.5f, w, h), depthRange);
    input.upload({raw, depthScale, {}, w, h});
    const std::vector<float> depth = downloaded(input.depth());

    for (size_t i = 0; i < raw.size(); ++i) {
        const float metres = static_cast<float>(raw[i]) * (1.f / depthScale);
        if (depthRange.contains(metres))
            EXPECT_EQ(depth[i], metres) << i;
        else
            EXPECT_TRUE(std::isnan(depth[i])) << i;
    }
    EXPECT_TRUE(std::isnan(depth[0])) << "no measurement";
    EXPECT_FLOAT_EQ(depth[51], 0.0102f);
    EXPECT_FLOAT_EQ(depth[50000], 10.f) << "the maximum is valid";
    EXPECT_TRUE(std::isnan(depth[50001]));
}

TEST(InputFrame, ConvertsBgrToPlanarRgb)
{
    // Every byte value in every channel
    const int w = 16, h = 16;
    std::vector<std::uint8_t> bgr(3 * w * h);
    for (size_t i = 0; i < w * h; ++i) {
        bgr[3 * i] = static_cast<std::uint8_t>(i);                 // blue
        bgr[3 * i + 1] = static_cast<std::uint8_t>(255 - i);       // green
        bgr[3 * i + 2] = static_cast<std::uint8_t>((7 * i) % 256); // red
    }

    InputFrame input = makeInputFrame(camera(10.f, 8.f, 8.f, w, h), {});
    input.upload({std::vector<std::uint16_t>(w * h, 5000), 5000.f, bgr, w, h});
    const std::vector<float> colors = downloaded(input.colors());

    const size_t n = w * h;
    for (size_t i = 0; i < n; ++i) {
        EXPECT_EQ(colors[i], static_cast<float>(bgr[3 * i + 2]) * (1.f / 255.f)) << i;
        EXPECT_EQ(colors[i + n], static_cast<float>(bgr[3 * i + 1]) * (1.f / 255.f)) << i;
        EXPECT_EQ(colors[i + 2 * n], static_cast<float>(bgr[3 * i]) * (1.f / 255.f)) << i;
    }
    // Full intensity is exactly 1
    EXPECT_EQ(colors[255 + 2 * n], 1.f);
}

TEST(InputFrame, AFrameWithoutColorsIsBlack)
{
    const int w = 8, h = 6;
    const std::vector<std::uint16_t> raw(w * h, 5000);
    InputFrame input = makeInputFrame(camera(10.f, 4.f, 3.f, w, h), {});
    input.upload({raw, 5000.f, std::vector<std::uint8_t>(3 * w * h, 200), w, h});
    input.upload({raw, 5000.f, {}, w, h});
    const std::vector<float> colors = downloaded(input.colors());
    EXPECT_TRUE(std::ranges::all_of(colors, [](float c) { return c == 0.f; }));
}

TEST(SurfaceMeasurement, BackprojectsDepth)
{
    const int w = 8, h = 6;
    std::vector<float> depthValues(w * h, 1.5f);
    depthValues[0] = kNaN;   // invalid

    SurfaceMeasurement measurement = makeSurfaceMeasurement(camera(10.f, 4.f, 3.f, w, h), 0.3f);
    measurement.compute(bufferOf(depthValues));
    const std::vector<float> vertices = downloaded(measurement.vertices());

    const Vec3 invalid = at(vertices, 0, w * h);
    EXPECT_TRUE(std::isnan(invalid.x) && std::isnan(invalid.y) && std::isnan(invalid.z));
    for (int y = 0; y < h; ++y) {
        for (int x = (y == 0 ? 1 : 0); x < w; ++x) {
            const Vec3 v = at(vertices, x + w * y, w * h);
            EXPECT_NEAR(v.x, (x - 4.f) / 10.f * 1.5f, 1e-5f);
            EXPECT_NEAR(v.y, (y - 3.f) / 10.f * 1.5f, 1e-5f);
            EXPECT_NEAR(v.z, 1.5f, 1e-6f);
        }
    }
}

TEST(SurfaceMeasurement, NormalsOfPlanes)
{
    const int w = 16, h = 12;
    SurfaceMeasurement measurement = makeSurfaceMeasurement(camera(20.f, 8.f, 6.f, w, h), 0.3f);

    // Plane z = a * x + c in camera coordinates, its normal is (-a, 0, 1) (pointing away from the camera)
    for (float a : {0.f, 0.5f, -0.8f}) {
        const float c = 2.f;
        std::vector<float> values(w * h);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                values[x + w * y] = c / (1.f - a * (x - 8.f) / 20.f);
        measurement.compute(bufferOf(values));
        const std::vector<float> normals = downloaded(measurement.normals());

        const float len = std::sqrt(a * a + 1.f);
        for (int i = 0; i < w * h; ++i) {
            const Vec3 n = at(normals, i, w * h);
            EXPECT_NEAR(n.x, -a / len, 1e-3f) << "a=" << a << " pixel " << i;
            EXPECT_NEAR(n.y, 0.f, 1e-3f) << "a=" << a << " pixel " << i;
            EXPECT_NEAR(n.z, 1.f / len, 1e-3f) << "a=" << a << " pixel " << i;
        }
    }
}

TEST(SurfaceMeasurement, NormalsAreNaNWhereTheNeighbourhoodIsInvalidOrDegenerate)
{
    // A fronto-parallel plane with one invalid depth: the normals of the pixel and of its four
    // neighbours are undefined, the others point away from the camera
    const int w = 8, h = 6, invalid = 3 + w * 2;
    std::vector<float> depth(w * h, 1.5f);
    depth[invalid] = kNaN;
    SurfaceMeasurement measurement = makeSurfaceMeasurement(camera(10.f, 4.f, 3.f, w, h), 0.3f);
    measurement.compute(bufferOf(depth));
    std::vector<float> normals = downloaded(measurement.normals());
    for (int i = 0; i < w * h; ++i) {
        const Vec3 n = at(normals, i, w * h);
        if (i == invalid || i == invalid - 1 || i == invalid + 1 || i == invalid - w || i == invalid + w) {
            EXPECT_TRUE(std::isnan(n.x) && std::isnan(n.y) && std::isnan(n.z)) << "pixel " << i;
        } else {
            EXPECT_EQ(n.x, 0.f) << "pixel " << i;
            EXPECT_EQ(n.y, 0.f) << "pixel " << i;
            EXPECT_NEAR(n.z, 1.f, 1e-6f) << "pixel " << i;
        }
    }

    // In an image one pixel wide or high, the differences along it are zero and so is their cross
    // product, which normalize() would return as a normal of zero length
    for (const auto& [width, height] : {std::pair{1, 6}, std::pair{8, 1}}) {
        SurfaceMeasurement line = makeSurfaceMeasurement(camera(10.f, 0.f, 0.f, width, height), 0.3f);
        line.compute(bufferOf(std::vector<float>(width * height, 1.5f)));
        normals = downloaded(line.normals());
        EXPECT_TRUE(std::ranges::all_of(normals, [](float c) { return std::isnan(c); })) << width << " x " << height;
    }
}

namespace {
// A fronto-parallel plane at depth planeDepth seen by a camera at the origin
struct PlaneSetup {
    static constexpr int w = 64, h = 48;
    Intrinsics intrinsics = camera(40.f, 32.f, 24.f, w, h);
    cl::Buffer depth;
    cl::Buffer color;

    explicit PlaneSetup(float planeDepth)
        : depth(bufferOf(std::vector<float>(w * h, planeDepth)))
    {
        std::vector<float> colors(w * h * 3);
        for (size_t i = 0; i < colors.size(); ++i)
            colors[i] = (i < w * h) ? 0.9f : ((i < 2 * w * h) ? 0.4f : 0.2f);
        color = bufferOf(colors);
    }

    void integrate(TsdfVolume& volume, const Eigen::Isometry3d& cameraToWorld = Eigen::Isometry3d::Identity()) const
    {
        volume.integrate(depth, color, intrinsics, cameraToWorld);
    }
};

// Sets the TSDF value of every voxel (x, y, z) of volume to value(x, y, z)
template <typename Value>
void setValues(const TsdfVolume& volume, Value value)
{
    const int res = volume.settings().resolution;
    std::vector<float> values(static_cast<size_t>(res) * res * res);
    for (int z = 0; z < res; ++z)
        for (int y = 0; y < res; ++y)
            for (int x = 0; x < res; ++x)
                values[x + res * (y + res * z)] = value(x, y, z);
    gpu::upload(testQueue(), volume.values(), std::span<const float>(values));
}
} // namespace

TEST(TsdfVolume, StartsUnobserved)
{
    const TsdfVolume volume = makeTsdfVolume({8, 2.f, 0.1f, 0.1f, 128.f});
    const std::vector<float> values = downloaded(volume.values());
    const std::vector<float> weights = downloaded(volume.weights());
    const std::vector<float> colors = downloaded(volume.colors());
    ASSERT_EQ(values.size(), 512u);
    ASSERT_EQ(colors.size(), 3 * 512u);
    EXPECT_TRUE(std::ranges::all_of(values, [](float v) { return std::isnan(v); }));
    EXPECT_TRUE(std::ranges::all_of(weights, [](float w) { return w == 0.f; }));
    EXPECT_TRUE(std::ranges::all_of(colors, [](float c) { return c == 0.f; }));
}

TEST(TsdfVolume, IntegrationOfPlaneMatchesDefinition)
{
    const int res = 32;
    const float size = 2.f, trunc = 0.1f, planeDepth = 0.5f;
    TsdfVolume volume = makeTsdfVolume({res, size, trunc, trunc, 128.f});
    PlaneSetup plane(planeDepth);
    plane.integrate(volume);

    const std::vector<float> values = downloaded(volume.values());
    const std::vector<float> weights = downloaded(volume.weights());
    const std::vector<float> colors = downloaded(volume.colors());

    // The voxel column through the optical axis projects exactly onto the principal point
    const int n = res * res * res;
    int updated = 0;
    for (int z = 0; z < res; ++z) {
        const int idx = res / 2 + res * (res / 2 + res * z);
        const float sdf = voxelZ(z, res, size) - planeDepth;
        float expectedValue = kNaN, expectedWeight = 0.f;
        if (voxelZ(z, res, size) >= 0.01f && sdf <= trunc) {
            expectedWeight = sdf > 0.f ? 1.f - sdf / trunc : 1.f;
            expectedValue = sdf > 0.f ? sdf / trunc : std::max(-1.f, sdf / trunc);
            ++updated;
            EXPECT_NEAR(colors[idx], 0.9f, 1e-5f);
            EXPECT_NEAR(colors[idx + n], 0.4f, 1e-5f);
            EXPECT_NEAR(colors[idx + 2 * n], 0.2f, 1e-5f);
        }
        if (std::isnan(expectedValue))
            EXPECT_TRUE(std::isnan(values[idx])) << "unobserved voxel z=" << z << " has value " << values[idx];
        else
            EXPECT_NEAR(values[idx], expectedValue, 1e-5f) << "z=" << z;
        EXPECT_NEAR(weights[idx], expectedWeight, 1e-5f) << "z=" << z;
    }
    EXPECT_GT(updated, 5);
}

TEST(TsdfVolume, ZeroWeightSampleDoesNotPoisonVoxel)
{
    // Voxel (4, 4, 6) of an 8^3 volume of 2 m lies exactly at (0, 0, 0.5) and projects onto pixel (8, 8).
    // With depth 0.25 and truncation 0.25 its sdf equals the truncation and the sample weight is 0.
    const int res = 8, w = 16, h = 16;
    const float size = 2.f, trunc = 0.25f;
    const Intrinsics intrinsics = camera(16.f, 8.f, 8.f, w, h);
    TsdfVolume volume = makeTsdfVolume({res, size, trunc, trunc, 128.f});
    const cl::Buffer color = bufferOf(std::vector<float>(w * h * 3, 0.5f));
    const int idx = 4 + res * (4 + res * 6);

    std::vector<float> values, weights, colors;
    auto integrateDepth = [&](float d) {
        volume.integrate(bufferOf(std::vector<float>(w * h, d)), color, intrinsics, Eigen::Isometry3d::Identity());
        values = downloaded(volume.values());
        weights = downloaded(volume.weights());
        colors = downloaded(volume.colors());
        // Every observed voxel has a valid distance and color
        for (int i = 0; i < res * res * res; ++i) {
            if (weights[i] > 0.f) {
                ASSERT_FALSE(std::isnan(values[i])) << "voxel " << i;
                ASSERT_FALSE(std::isnan(colors[i])) << "voxel " << i;
            }
        }
    };

    integrateDepth(0.25f);
    // The zero weight sample leaves the voxel unobserved
    EXPECT_EQ(weights[idx], 0.f);
    EXPECT_TRUE(std::isnan(values[idx]));

    // A later measurement (sdf 0.05, weight 0.8) defines the voxel
    integrateDepth(0.45f);
    EXPECT_NEAR(weights[idx], 0.8f, 1e-5f);
    EXPECT_NEAR(values[idx], 0.2f, 1e-5f);
    EXPECT_NEAR(colors[idx], 0.5f, 1e-5f);
}

TEST(TsdfVolume, WeightsAreLimitedToMaxWeight)
{
    const int res = 32;
    TsdfVolume volume = makeTsdfVolume({res, 2.f, 0.1f, 0.1f, 3.f});
    PlaneSetup plane(0.5f);
    for (int i = 0; i < 10; ++i)
        plane.integrate(volume);

    const std::vector<float> weights = downloaded(volume.weights());
    const std::vector<float> values = downloaded(volume.values());
    EXPECT_FLOAT_EQ(*std::ranges::max_element(weights), 3.f);

    // Voxels in front of the surface get weight 1 per frame and saturate
    const int idx = res / 2 + res * (res / 2 + res * (res / 2 + 2));
    EXPECT_FLOAT_EQ(weights[idx], 3.f);
    EXPECT_FLOAT_EQ(values[idx], -1.f);
}

TEST(TsdfVolume, FusesTheVoxelsWhoseNearestPixelIsInTheImage)
{
    // Voxels (3, 4, 6), (4, 4, 6) and (5, 4, 6) of an 8^3 volume of 2 m lie at x = -0.25, 0 and 0.25
    // m and z = 0.5 m. In a 16 pixel wide image they project onto u = -0.5, the left border of the
    // first column, u = 7.5 and u = 15.5, the right border of the last column, which belongs to the
    // pixel after it.
    const int res = 8, w = 16, h = 16;
    TsdfVolume volume = makeTsdfVolume({res, 2.f, 0.25f, 0.25f, 128.f});
    volume.integrate(bufferOf(std::vector<float>(w * h, 0.5f)), bufferOf(std::vector<float>(3 * w * h, 0.5f)),
                     {16.f, 16.f, 7.5f, 7.5f, w, h}, Eigen::Isometry3d::Identity());

    const std::vector<float> weights = downloaded(volume.weights());
    const auto weight = [&](int x) { return weights[x + res * (4 + res * 6)]; };
    EXPECT_EQ(weight(3), 1.f);
    EXPECT_EQ(weight(4), 1.f);
    EXPECT_EQ(weight(5), 0.f);
}

TEST(TsdfVolume, ColorsAreTheWeightedMeanOfTheFrames)
{
    // Voxel (4, 4, 6) of an 8^3 volume of 2 m lies at (0, 0, 0.5) and projects onto pixel (8, 8). It
    // is 5 cm behind the surface at 0.45 m (weight 0.8) and 10 cm in front of the surface at 0.6 m
    // (weight 1), each seen in another color.
    const int res = 8, w = 16, h = 16;
    const float trunc = 0.25f;
    TsdfVolume volume = makeTsdfVolume({res, 2.f, trunc, trunc, 128.f});
    const auto image = [&](float value) { return bufferOf(std::vector<float>(w * h, value)); };
    const auto colors = [&](float red, float green, float blue) {
        std::vector<float> planes(3 * w * h, red);
        std::fill(planes.begin() + w * h, planes.begin() + 2 * w * h, green);
        std::fill(planes.begin() + 2 * w * h, planes.end(), blue);
        return bufferOf(planes);
    };
    const Intrinsics intrinsics = camera(16.f, 8.f, 8.f, w, h);
    volume.integrate(image(0.45f), colors(0.9f, 0.4f, 0.2f), intrinsics, Eigen::Isometry3d::Identity());
    volume.integrate(image(0.6f), colors(0.1f, 0.7f, 0.5f), intrinsics, Eigen::Isometry3d::Identity());

    const int idx = 4 + res * (4 + res * 6), n = res * res * res;
    const std::vector<float> weights = downloaded(volume.weights());
    const std::vector<float> values = downloaded(volume.values());
    const std::vector<float> fused = downloaded(volume.colors());
    EXPECT_NEAR(weights[idx], 1.8f, 1e-5f);
    EXPECT_NEAR(values[idx], (0.8f * 0.2f + 1.f * -0.4f) / 1.8f, 1e-5f);
    EXPECT_NEAR(fused[idx], (0.8f * 0.9f + 1.f * 0.1f) / 1.8f, 1e-5f);
    EXPECT_NEAR(fused[idx + n], (0.8f * 0.4f + 1.f * 0.7f) / 1.8f, 1e-5f);
    EXPECT_NEAR(fused[idx + 2 * n], (0.8f * 0.2f + 1.f * 0.5f) / 1.8f, 1e-5f);
}

TEST(TsdfVolume, IgnoresAPoseThatIsNotFinite)
{
    const float inf = std::numeric_limits<float>::infinity();
    TsdfVolume volume = makeTsdfVolume({32, 2.f, 0.1f, 0.1f, 128.f});
    PlaneSetup plane(0.5f);
    for (const float value : {kNaN, inf}) {
        Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
        pose(0, 3) = value;
        plane.integrate(volume, pose);
    }
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose(1, 1) = kNaN;
    plane.integrate(volume, pose);

    const std::vector<float> values = downloaded(volume.values());
    const std::vector<float> weights = downloaded(volume.weights());
    EXPECT_TRUE(std::ranges::all_of(values, [](float v) { return std::isnan(v); }));
    EXPECT_TRUE(std::ranges::all_of(weights, [](float w) { return w == 0.f; }));
}

TEST(Raycaster, RecoversIntegratedPlane)
{
    const int res = 64;
    const float size = 2.f, planeDepth = 0.6f;
    TsdfVolume volume = makeTsdfVolume({res, size, 0.1f, 0.1f, 128.f});
    PlaneSetup plane(planeDepth);
    for (int i = 0; i < 3; ++i)
        plane.integrate(volume);

    Raycaster rc = makeRaycaster(plane.intrinsics);
    rc.raycast(volume, Eigen::Isometry3d::Identity());
    const std::vector<float> depth = downloaded(rc.depth());
    const std::vector<float> normalMap = downloaded(rc.normals());
    const std::vector<float> colorMap = downloaded(rc.colors());
    const std::vector<float> vertexMap = downloaded(rc.vertices());

    const size_t n = PlaneSetup::w * PlaneSetup::h;
    const float voxelSize = size / res;
    // At the border of the camera frustum observed voxels are next to voxels that were never
    // updated. Those must not shift the surface (with an initial value of -1 the error was more
    // than one voxel), but the estimate there is less precise than in the interior.
    const int border = 4;
    int interiorHits = 0, interior = 0, borderHits = 0, normals = 0;
    float maxInteriorError = 0.f, maxBorderError = 0.f;
    for (size_t i = 0; i < n; ++i) {
        const int x = static_cast<int>(i % PlaneSetup::w), y = static_cast<int>(i / PlaneSetup::w);
        const bool isInterior =
            !(x < border || y < border || x + border >= PlaneSetup::w || y + border >= PlaneSetup::h);
        if (isInterior)
            ++interior;
        const float d = depth[i];
        if (std::isnan(d))
            continue;
        const float error = std::fabs(d - planeDepth);
        if (isInterior) {
            ++interiorHits;
            maxInteriorError = std::max(maxInteriorError, error);
        } else {
            ++borderHits;
            maxBorderError = std::max(maxBorderError, error);
        }
        EXPECT_NEAR(at(vertexMap, i, n).z, d, 1e-4f) << "pixel " << i;
        // Normals are only defined where the neighbourhood was observed completely
        const Vec3 normal = at(normalMap, i, n);
        if (!std::isnan(normal.z)) {
            ++normals;
            EXPECT_GT(normal.z, 0.99f) << "pixel " << i;
        }
        EXPECT_NEAR(at(colorMap, i, n).x, 0.9f, 1e-3f) << "pixel " << i;
    }
    EXPECT_EQ(interiorHits, interior);
    EXPECT_GT(borderHits, 0);
    EXPECT_GE(normals, interior);
    EXPECT_LT(maxInteriorError, 0.25f * voxelSize);
    EXPECT_LT(maxBorderError, 0.5f * voxelSize);
}

TEST(Raycaster, NormalsMatchAnalyticNormals)
{
    // The volume holds the exact signed distances of a tilted plane and of a sphere in front of it
    // (positive behind the surfaces, as after integration), seen by an oblique camera. The normals
    // have three significant components in the volume and in the camera frame, so swapped or
    // negated gradient components or a wrong rotation into the camera frame are noticed.
    // Integrated depth maps would add the errors of projective distances, which reach several
    // degrees at oblique views.
    const int res = 128, w = 128, h = 96;
    const float size = 2.f, voxelSize = size / res, band = 4.f * voxelSize;
    const float degree = 3.14159265f / 180.f;
    const Eigen::Vector3f planeNormal = Eigen::Vector3f(0.3f, -0.4f, 1.f).normalized();
    const float planeOffset = 0.5f;   // plane: planeNormal . x = planeOffset
    const Eigen::Vector3f center(-0.1f, 0.05f, 0.f);
    const float radius = 0.3f;
    const auto planeDistance = [&](const Eigen::Vector3f& p) { return planeNormal.dot(p) - planeOffset; };
    const auto sphereDistance = [&](const Eigen::Vector3f& p) { return radius - (p - center).norm(); };

    TsdfVolume volume = makeTsdfVolume({res, size, 0.1f, 0.1f, 128.f});
    std::vector<float> values(res * res * res);
    for (int z = 0; z < res; ++z)
        for (int y = 0; y < res; ++y)
            for (int x = 0; x < res; ++x) {
                // Voxel i lies at i * voxelSize - size / 2
                const Eigen::Vector3f p =
                    Eigen::Vector3f((float)x, (float)y, (float)z) * voxelSize - Eigen::Vector3f::Constant(size / 2);
                const float distance = std::max(planeDistance(p), sphereDistance(p));
                values[x + res * (y + res * z)] = std::max(-1.f, std::min(1.f, distance / band));
            }
    gpu::upload(testQueue(), volume.values(), std::span<const float>(values));

    // Looks at the sphere from 1.2 m, the optical axis is 48 degrees off the plane normal
    const Eigen::Matrix3f rotation = (Eigen::AngleAxisf(30.f * degree, Eigen::Vector3f::UnitY()) *
                                      Eigen::AngleAxisf(-25.f * degree, Eigen::Vector3f::UnitX()))
                                         .toRotationMatrix();
    const Eigen::Vector3f position = center - 1.2f * rotation.col(2);
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.linear() = rotation.cast<double>();
    pose.translation() = position.cast<double>();
    Raycaster rc = makeRaycaster(camera(100.f, w / 2.f, h / 2.f, w, h));
    rc.raycast(volume, pose);
    const std::vector<float> vertexMap = downloaded(rc.vertices());
    const std::vector<float> normalMap = downloaded(rc.normals());

    const size_t n = (size_t)w * h;
    int planePixels = 0, spherePixels = 0, nanErrors = 0;
    float maxPlaneError = 0.f, maxSphereError = 0.f;
    for (size_t i = 0; i < n; ++i) {
        const Vec3 vertex = at(vertexMap, i, n);
        const Vec3 normal = at(normalMap, i, n);
        // The normal is undefined (all components NaN) where the neighbourhood of the hit is
        // incomplete, here only at the volume border. Only some NaN components are an error.
        if (std::isnan(vertex.z) || (std::isnan(normal.x) && std::isnan(normal.y) && std::isnan(normal.z)))
            continue;
        const Eigen::Vector3f p = rotation * Eigen::Vector3f(vertex.x, vertex.y, vertex.z) + position;
        const bool onSphere = std::fabs(sphereDistance(p)) < std::fabs(planeDistance(p));
        // In the camera frame and pointing away from the camera, like the raycast normals
        const Eigen::Vector3f expected =
            rotation.transpose() * (onSphere ? Eigen::Vector3f(center - p).normalized() : planeNormal);
        // A NaN component makes the error NaN: std::clamp keeps it, and it is counted because
        // std::max below would drop it
        const float error =
            std::acos(std::clamp(expected.dot(Eigen::Vector3f(normal.x, normal.y, normal.z)), -1.f, 1.f)) / degree;
        if (std::isnan(error))
            ++nanErrors;
        if (onSphere) {
            ++spherePixels;
            maxSphereError = std::max(maxSphereError, error);
        } else {
            ++planePixels;
            maxPlaneError = std::max(maxPlaneError, error);
        }
    }
    // The sphere covers about 2090 pixels, the plane fills most of the rest inside the volume
    EXPECT_GT(spherePixels, 2000);
    EXPECT_GT(planePixels, 4000);
    EXPECT_LT(maxPlaneError, 1.f);
    EXPECT_LT(maxSphereError, 1.f);
    EXPECT_EQ(nanErrors, 0);
}

TEST(Raycaster, FindsTheSurfaceBetweenUnobservedVoxels)
{
    // A fronto-parallel plane 0.53 m in front of the camera, of which the voxels with odd x were never
    // observed: every sample of the rays has unobserved corners. The surface search interpolates the
    // observed ones and finds the plane, while the normals, which require completely observed
    // neighbourhoods, stay undefined.
    const int res = 32, w = 16, h = 12;
    const float size = 2.f, planeDepth = 0.53f, band = 4.f * size / res;
    const TsdfVolume volume = makeTsdfVolume({res, size, 0.1f, 0.1f, 128.f});
    setValues(volume, [&](int x, int, int z) {
        return x % 2 == 1 ? kNaN : std::clamp((voxelZ(z, res, size) - planeDepth) / band, -1.f, 1.f);
    });
    Raycaster rc = makeRaycaster(camera(20.f, 7.5f, 5.5f, w, h));
    rc.raycast(volume, Eigen::Isometry3d::Identity());

    const std::vector<float> depth = downloaded(rc.depth());
    const std::vector<float> normals = downloaded(rc.normals());
    for (size_t i = 0; i < depth.size(); ++i) {
        EXPECT_NEAR(depth[i], planeDepth, 1e-4f) << "pixel " << i;
        EXPECT_TRUE(std::isnan(normals[i])) << "pixel " << i;
    }
}

TEST(Raycaster, FindsOnlySurfacesSeenFromTheFront)
{
    // The camera is behind a surface (positive TSDF), whose back it sees at 0.27 m, and in front of a
    // surface at 0.53 m (negative TSDF). Only the crossing from negative to positive values is a
    // surface seen from the front.
    const int res = 32, w = 16, h = 12;
    const float size = 2.f, band = 2.f * size / res;
    const TsdfVolume volume = makeTsdfVolume({res, size, 0.1f, 0.1f, 128.f});
    setValues(volume, [&](int, int, int z) {
        const float distance = std::max(0.27f - voxelZ(z, res, size), voxelZ(z, res, size) - 0.53f);
        return std::clamp(distance / band, -1.f, 1.f);
    });
    Raycaster rc = makeRaycaster(camera(20.f, 7.5f, 5.5f, w, h));
    rc.raycast(volume, Eigen::Isometry3d::Identity());

    const std::vector<float> depth = downloaded(rc.depth());
    for (size_t i = 0; i < depth.size(); ++i)
        EXPECT_NEAR(depth[i], 0.53f, 1e-4f) << "pixel " << i;
}

TEST(Raycaster, NormalsAreNaNWhereTheGradientIsZero)
{
    // The TSDF alternates between -1 and 1 from voxel to voxel along z. The ray along the optical axis
    // finds a zero crossing half a voxel from the camera, but the central differences around it cancel
    // exactly: normalize() would turn the zero gradient into a normal of zero length.
    const int res = 32;
    const float size = 2.f;
    const TsdfVolume volume = makeTsdfVolume({res, size, 0.1f, 0.1f, 128.f});
    setValues(volume, [](int, int, int z) { return z % 2 == 0 ? -1.f : 1.f; });
    Raycaster rc = makeRaycaster(camera(10.f, 0.f, 0.f, 1, 1));
    rc.raycast(volume, Eigen::Isometry3d::Identity());

    EXPECT_NEAR(downloaded(rc.depth())[0], 0.5f * size / res, 1e-6f);
    const Vec3 vertex = at(downloaded(rc.vertices()), 0, 1);
    EXPECT_EQ(vertex.x, 0.f);
    EXPECT_EQ(vertex.y, 0.f);
    EXPECT_TRUE(std::ranges::all_of(downloaded(rc.normals()), [](float c) { return std::isnan(c); }));
}

TEST(Raycaster, FindsNoSurfaceFromAPoseThatIsNotFinite)
{
    TsdfVolume volume = makeTsdfVolume({64, 2.f, 0.1f, 0.1f, 128.f});
    PlaneSetup plane(0.6f);
    plane.integrate(volume);
    Raycaster rc = makeRaycaster(plane.intrinsics);
    for (const float value : {kNaN, std::numeric_limits<float>::infinity()}) {
        Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
        pose(2, 3) = value;
        rc.raycast(volume, pose);
        const std::vector<float> depth = downloaded(rc.depth());
        const std::vector<float> colors = downloaded(rc.colors());
        EXPECT_TRUE(std::ranges::all_of(depth, [](float d) { return std::isnan(d); })) << value;
        EXPECT_TRUE(std::ranges::all_of(colors, [](float c) { return c == 0.f; })) << value;
    }
}

TEST(Raycaster, FindsNoSurfaceAlongRaysWithoutADirection)
{
    // Finite inputs for which the two points that define the ray through a pixel coincide in voxel
    // coordinates, so that normalize() returns the zero vector: a pose without a rotation (its linear
    // part is zero, which Isometry3d does not prevent), and a volume of 1e8 m, in which one metre is
    // below the precision of the voxel coordinates. The box test bounded such rays only at 3e7
    // steps, about a second per pixel on PoCL: for this image a regression exceeds the timeout.
    TsdfVolume volume = makeTsdfVolume({64, 2.f, 0.1f, 0.1f, 128.f});
    PlaneSetup plane(0.6f);
    plane.integrate(volume);
    Raycaster rc = makeRaycaster(plane.intrinsics);
    const auto findsNoSurface = [&rc](const TsdfVolume& v, const Eigen::Isometry3d& pose) {
        rc.raycast(v, pose);
        const std::vector<float> depth = downloaded(rc.depth());
        return std::ranges::all_of(depth, [](float d) { return std::isnan(d); });
    };
    EXPECT_FALSE(findsNoSurface(volume, Eigen::Isometry3d::Identity()));

    Eigen::Isometry3d withoutRotation = Eigen::Isometry3d::Identity();
    withoutRotation.linear().setZero();
    EXPECT_TRUE(findsNoSurface(volume, withoutRotation));
    const TsdfVolume huge = makeTsdfVolume({64, 1e8f, 0.1f, 0.1f, 128.f});
    EXPECT_TRUE(findsNoSurface(huge, Eigen::Isometry3d::Identity()));
}

TEST(Raycaster, RejectsRaycastsThatCouldTakeTooLong)
{
    // At most 1775 steps along the rays through a volume of resolution 1024, for at most 2419699 pixels
    EXPECT_NO_THROW(Raycaster::checkSteps(camera(10.f, 4.f, 3.f, 2419699, 1), 1024));
    EXPECT_EQ(messageOf<std::invalid_argument>([] { Raycaster::checkSteps(camera(10.f, 4.f, 3.f, 2419700, 1), 1024); }),
              "Raycaster: a raycast of a volume of resolution 1024 into an image of 2419700 x 1 pixels could take "
              "4294967500 steps, more than 4294967296");
    EXPECT_NO_THROW(Raycaster::checkSteps(camera(1000.f, 959.5f, 539.5f, 1920, 1080), TsdfVolume::kMaxResolution));
    EXPECT_NO_THROW(Raycaster::checkSteps(camera(2000.f, 1919.5f, 1079.5f, 3840, 2160), 297));
    EXPECT_THROW(Raycaster::checkSteps(camera(2000.f, 1919.5f, 1079.5f, 3840, 2160), 298), std::invalid_argument);
    EXPECT_THROW(Raycaster::checkSteps(camera(10.f, 4.f, 3.f, 0, 6), 8), std::invalid_argument);
}

TEST(Raycaster, TerminatesForEveryRayDirection)
{
    // Rays whose direction has only negative components never exceeded the upper volume bounds,
    // the original loop condition only checked those and never terminated.
    const int w = 16, h = 12;
    const TsdfVolume volume = makeTsdfVolume({32, 2.f, 0.1f, 0.1f, 128.f});
    Raycaster rc = makeRaycaster(camera(100.f, 8.f, 6.f, w, h));

    const Eigen::Vector3f viewDirs[] = {
        Eigen::Vector3f(-1.f, -1.f, -1.f), Eigen::Vector3f(0.f, 0.f, -1.f), Eigen::Vector3f(1.f, 1.f, 1.f),
        Eigen::Vector3f(-1.f, 0.f, 0.f)};
    for (const Eigen::Vector3f& dir : viewDirs) {
        for (float distance : {0.f, 3.f}) {
            Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
            pose.linear() = Eigen::Quaternionf::FromTwoVectors(Eigen::Vector3f::UnitZ(), dir.normalized())
                                .toRotationMatrix()
                                .cast<double>();
            // distance 3: camera outside of the volume looking away from it
            pose.translation() = (distance * dir.normalized()).cast<double>();
            rc.raycast(volume, pose);
            const std::vector<float> depth = downloaded(rc.depth());
            EXPECT_TRUE(std::ranges::all_of(depth, [](float d) { return std::isnan(d); }));
        }
    }
}

} // namespace kinfu::test
