// Tests of the device functions of the kernels: those that all programs share (common.cl) and those
// that a kernel defines for itself. The test kernels in kernel_helpers.cl evaluate them on the
// device that runs the kernels, so the tests also cover how the host passes matrices to it.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <limits>
#include <vector>

#include <CL/opencl.hpp>
#include <Eigen/Dense>
#include <gtest/gtest.h>

#include "embedded_kernels.hpp"
#include "gpu/kernel_arguments.hpp"
#include "gpu/program.hpp"
#include "kinfu/depth_range.hpp"
#include "kinfu/gpu/buffer.hpp"
#include "test_common.hpp"

namespace kinfu::test {
namespace {

const float kNaN = std::numeric_limits<float>::quiet_NaN();

// The functions under test, built like a program of the reconstruction: common.cl in front of the
// kernel source, here raycast_volume.cl, which defines the interpolations and intersectBox, followed
// by the test kernels.
const cl::Program& helperProgram()
{
    static const cl::Program program = gpu::buildProgram(
        testContext(), openclEnvironment().device.device(), "the test kernels",
        {kernels::common_cl, kernels::raycast_volume_cl, kernels::kernel_helpers_cl}, kProgramOptions);
    return program;
}

cl::Buffer bufferOf(std::vector<float> values)
{
    return {testContext(), CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(float) * values.size(), values.data()};
}

// Runs a test kernel with one work-item per input of inputSize floats and returns the outputSize
// floats of every work-item. arguments are the kernel arguments between the input and the output.
template <typename... Arguments>
std::vector<float> evaluate(const char* kernelName, const std::vector<float>& inputs, std::size_t inputSize,
                            std::size_t outputSize, Arguments... arguments)
{
    cl::CommandQueue queue = testQueue();
    const std::size_t count = inputs.size() / inputSize;
    const cl::Buffer input = bufferOf(inputs);
    const cl::Buffer output(testContext(), CL_MEM_WRITE_ONLY, sizeof(float) * count * outputSize);
    cl::KernelFunctor<cl::Buffer, Arguments..., cl::Buffer> kernel(helperProgram(), kernelName);
    kernel(cl::EnqueueArgs(queue, cl::NDRange(count)), input, arguments..., output);
    return gpu::download<float>(queue, output);
}

// A volume of kVolumeRes^3 voxels for the interpolations. The unobserved voxels are spread so that some
// cells are observed completely and the others miss one or two corners. The TSDF, the colors and the
// weights at interpolationPoints() are multiples of small powers of two, so that their sums are exact in
// float.
constexpr int kVolumeRes = 4;

bool isObserved(int x, int y, int z)
{
    return (x + 2 * y + 3 * z) % 8 != 0;
}

float voxelValue(int x, int y, int z)
{
    return static_cast<float>((7 * x + 5 * y + 3 * z * z) % 17 - 8) / 8.f;
}

// value(x, y, z) of all voxels, unobserved for those that are not observed
template <typename Value>
std::vector<float> volumeOf(Value value, float unobserved)
{
    std::vector<float> voxels;
    for (int z = 0; z < kVolumeRes; ++z)
        for (int y = 0; y < kVolumeRes; ++y)
            for (int x = 0; x < kVolumeRes; ++x)
                voxels.push_back(isObserved(x, y, z) ? value(x, y, z) : unobserved);
    return voxels;
}

// All points at quarters of a voxel at which the interpolations are defined. At the points on a voxel,
// an edge or a face of a cell, corners of the cell have no weight.
std::vector<float> interpolationPoints()
{
    const int steps = 4 * (kVolumeRes - 1);
    std::vector<float> points;
    for (int z = 0; z < steps; ++z)
        for (int y = 0; y < steps; ++y)
            for (int x = 0; x < steps; ++x)
                for (const int i : {x, y, z})
                    points.push_back(static_cast<float>(i) / 4.f);
    return points;
}

// The trilinear interpolation by its definition: the weighted mean over the observed corners
struct Interpolation {
    double mean;    // NaN if no corner with a weight is observed
    bool complete;  // whether every corner with a weight is observed
};

template <typename Value>
Interpolation interpolationOf(const float* point, Value value)
{
    double sum = 0.;
    double weightSum = 0.;
    bool complete = true;
    const int x = static_cast<int>(point[0]), y = static_cast<int>(point[1]), z = static_cast<int>(point[2]);
    const auto weightOf = [](int corner, float coordinate) { return 1. - std::abs(double{coordinate} - corner); };
    for (const int cz : {z, z + 1})
        for (const int cy : {y, y + 1})
            for (const int cx : {x, x + 1}) {
                const double weight = weightOf(cx, point[0]) * weightOf(cy, point[1]) * weightOf(cz, point[2]);
                if (weight == 0.)
                    continue;
                if (!isObserved(cx, cy, cz)) {
                    complete = false;
                    continue;
                }
                sum += weight * value(cx, cy, cz);
                weightSum += weight;
            }
    return {weightSum > 0. ? sum / weightSum : std::numeric_limits<double>::quiet_NaN(), complete};
}

} // namespace

TEST(KernelHelpers, IsValidDepth)
{
    // Depths above the minimum up to and including the maximum are valid, like DepthRange::contains
    const std::vector<float> depths{1.f, 3.f, 0.0101f, 0.01f, 0.f, -1.f, 3.0001f, kNaN};
    EXPECT_EQ(evaluate("is_valid_depth", depths, 1, 1, 0.01f, 3.f),
              (std::vector<float>{1.f, 1.f, 1.f, 0.f, 0.f, 0.f, 0.f, 0.f}));
    EXPECT_EQ(evaluate("is_valid_depth", depths, 1, 1, 0.f, 1.f),
              (std::vector<float>{1.f, 0.f, 1.f, 1.f, 0.f, 0.f, 0.f, 0.f}));
    for (const float depth : depths) {
        const DepthRange range{0.01f, 3.f};
        EXPECT_EQ(evaluate("is_valid_depth", {depth}, 1, 1, range.min, range.max)[0], range.contains(depth) ? 1.f : 0.f)
            << depth;
    }
}

TEST(KernelHelpers, IntersectBoxRejectsRaysThatAreNotFinite)
{
    // Rays in voxels against the box that the raycast marches through, a step per voxel from tNear
    // to tFar, in a volume of 64 voxels. Since fmin and fmax ignore NaN, the slab test alone let
    // (0, 0, NaN) from (32, 32, NaN) through with tFar 3e7, from the clamped inverses of the zero
    // components. rusticl's normalize() returned that direction for a pose with a NaN translation,
    // and the raycast hung the GPU.
    const auto intersect = [](const std::vector<float>& originAndDirection) {
        return evaluate("intersect_box", originAndDirection, 6, 3, 1.f, 62.f);
    };
    EXPECT_EQ(intersect({32.f, 32.f, 32.f, 0.f, 0.f, 1.f}), (std::vector<float>{1.f, 0.f, 30.f}));
    EXPECT_EQ(intersect({32.f, 32.f, -10.f, 0.f, 0.f, 1.f}), (std::vector<float>{1.f, 11.f, 72.f}));

    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> miss{0.f, 0.f, 0.f};
    EXPECT_EQ(intersect({32.f, 32.f, kNaN, 0.f, 0.f, kNaN}), miss);
    EXPECT_EQ(intersect({32.f, 32.f, inf, 0.f, 0.f, kNaN}), miss);
    EXPECT_EQ(intersect({32.f, 32.f, 32.f, kNaN, 0.f, 0.f}), miss);
    EXPECT_EQ(intersect({32.f, 32.f, inf, 0.f, 0.f, 1.f}), miss);
}

TEST(KernelHelpers, IntersectBoxRejectsDirectionsThatAreNotOfUnitLength)
{
    // normalize() returns the zero vector for a ray whose two points coincide in float, e.g. in a
    // volume of 1e8 m. The clamped inverses of its components bounded it at tFar 3e7, like a ray with
    // NaN components.
    const auto intersect = [](const std::vector<float>& originAndDirection) {
        return evaluate("intersect_box", originAndDirection, 6, 3, 1.f, 62.f);
    };
    const std::vector<float> miss{0.f, 0.f, 0.f};
    EXPECT_EQ(intersect({32.f, 32.f, 32.f, 0.f, 0.f, 0.f}), miss);
    EXPECT_EQ(intersect({32.f, 32.f, 32.f, 0.f, 0.f, 0.1f}), miss);
    EXPECT_EQ(intersect({32.f, 32.f, 32.f, 0.f, 0.f, -1.f}), (std::vector<float>{1.f, 0.f, 31.f}));
}

TEST(KernelHelpers, InterpolatesTheTsdfOfTheObservedCorners)
{
    const std::vector<float> points = interpolationPoints();
    const cl::Buffer values = bufferOf(volumeOf(voxelValue, kNaN));
    const cl_uint res = kVolumeRes;
    const std::vector<float> skipping = evaluate("interpolate_tsdf", points, 3, 1, values, res, cl_int{1});
    const std::vector<float> complete = evaluate("interpolate_tsdf", points, 3, 1, values, res, cl_int{0});
    int incomplete = 0, undefined = 0;
    for (std::size_t i = 0; i < skipping.size(); ++i) {
        const float* point = &points[3 * i];
        SCOPED_TRACE(::testing::Message() << point[0] << ' ' << point[1] << ' ' << point[2]);
        const Interpolation expected = interpolationOf(point, voxelValue);
        if (std::isnan(expected.mean)) {
            ++undefined;
            EXPECT_TRUE(std::isnan(skipping[i])) << skipping[i];
        } else {
            EXPECT_FLOAT_EQ(skipping[i], static_cast<float>(expected.mean));
        }
        if (!expected.complete) {
            ++incomplete;
            EXPECT_TRUE(std::isnan(complete[i])) << complete[i];
        } else {
            EXPECT_FLOAT_EQ(complete[i], static_cast<float>(expected.mean));
        }
    }
    // The volume has points of all three kinds
    EXPECT_GT(undefined, 0);
    EXPECT_GT(incomplete, undefined);
    EXPECT_LT(static_cast<std::size_t>(incomplete), skipping.size());
}

TEST(KernelHelpers, InterpolatesTheColorsOfTheObservedCorners)
{
    // Unobserved voxels have a color that no mean of the others reaches
    const std::vector<float> points = interpolationPoints();
    const auto channel = [](int c) {
        return [c](int x, int y, int z) { return static_cast<float>((3 * x + 5 * y + 7 * z + c) % 8) / 8.f; };
    };
    std::vector<float> colors;
    for (const int c : {0, 1, 2})
        std::ranges::copy(volumeOf(channel(c), 1000.f), std::back_inserter(colors));
    const std::vector<float> interpolated =
        evaluate("interpolate_colors", points, 3, 3, bufferOf(colors), bufferOf(volumeOf(voxelValue, kNaN)),
                 cl_uint{kVolumeRes});
    for (std::size_t i = 0; i < interpolated.size(); ++i) {
        const float* point = &points[i / 3 * 3];
        const double expected = interpolationOf(point, channel(static_cast<int>(i % 3))).mean;
        // Black where no corner is observed
        EXPECT_FLOAT_EQ(interpolated[i], std::isnan(expected) ? 0.f : static_cast<float>(expected))
            << point[0] << ' ' << point[1] << ' ' << point[2] << " channel " << i % 3;
    }
}

TEST(KernelHelpers, VoxelGlobalConversionRoundTrip)
{
    const cl_uint res = 128;
    const float size = 3.f;
    const std::vector<float> points = {0.3f, -0.7f, 1.1f, 0.f, 0.f, 0.f};
    const std::vector<float> voxels = evaluate("convert_global_voxel", points, 3, 3, res, size);
    // the volume is centered at the origin
    EXPECT_FLOAT_EQ(voxels[3], 64.f);
    EXPECT_FLOAT_EQ(voxels[4], 64.f);
    EXPECT_FLOAT_EQ(voxels[5], 64.f);

    const std::vector<float> back = evaluate("convert_voxel_global", voxels, 3, 3, res, size);
    for (std::size_t i = 0; i < points.size(); ++i)
        EXPECT_NEAR(back[i], points[i], 1e-5f) << i;
}

TEST(KernelHelpers, ProjectPointWithIntrinsics)
{
    Eigen::Matrix3f k; // fx = 500, fy = 400, cx = 320, cy = 240
    k << 500.f, 0.f, 320.f, 0.f, 400.f, 240.f, 0.f, 0.f, 1.f;
    const std::vector<float> pixel = evaluate("project_point", {0.2f, -0.1f, 2.f}, 3, 2, gpu::toFloat16(k));
    EXPECT_FLOAT_EQ(pixel[0], 320.f + 500.f * 0.1f);
    EXPECT_FLOAT_EQ(pixel[1], 240.f - 400.f * 0.05f);
}

TEST(KernelHelpers, ThreeByThreeMatrixArgumentIsTheUpperLeftBlock)
{
    // A 3x3 matrix is passed as the upper left block of a 4x4 matrix, the other entries must not
    // leak into the products on the device
    cl_float16 m = gpu::toFloat16(Eigen::Matrix3f(Eigen::Matrix3f::Identity() * 2.f));
    for (const int unused : {3, 7, 11, 12, 13, 14, 15})
        m.s[unused] = kNaN;
    EXPECT_EQ(evaluate("multiply_matrix_vector", {1.f, 2.f, 3.f}, 3, 3, m), (std::vector<float>{2.f, 4.f, 6.f}));
}

TEST(KernelHelpers, TransformsWithRowMajorMatrices)
{
    // 90 degrees about z and a translation
    Eigen::Isometry3d t = Eigen::Isometry3d::Identity();
    t.linear() << 0, -1, 0, 1, 0, 0, 0, 0, 1;
    t.translation() << 1., 2., 3.;
    EXPECT_EQ(evaluate("transform_vector", {1.f, 2.f, 3.f}, 3, 3, gpu::toFloat16(t)),
              (std::vector<float>{-1.f, 3.f, 6.f}));

    // Normals are only rotated, and normalized
    const std::vector<float> normal = evaluate("transform_normal", {2.f, 0.f, 0.f}, 3, 3, gpu::toFloat16(t));
    EXPECT_NEAR(normal[0], 0.f, 1e-6f);
    EXPECT_NEAR(normal[1], 1.f, 1e-6f);
    EXPECT_NEAR(normal[2], 0.f, 1e-6f);
}

} // namespace kinfu::test
