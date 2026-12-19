// The ICP reduction kernel against the CPU reference and the documented layout, at every work-group
// size the reduction supports.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <numbers>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

#include "icp_program.hpp"
#include "kernels/icp_layout.h"
#include "kinfu/gpu/error.hpp"
#include "kinfu/icp.hpp"
#include "point_scenes.hpp"
#include "reference.hpp"
#include "tracking_environment.hpp"

namespace kinfu::test {
namespace {

// Uniform samples from a fixed engine (std::uniform_real_distribution is implementation-defined).
class Uniform {
public:
    explicit Uniform(std::uint32_t seed) : engine_(seed) {}
    double operator()(double low, double high)
    {
        return low + (high - low) * (static_cast<double>(engine_()) + 0.5) / 4294967296.;
    }
    std::size_t index(std::size_t count) { return static_cast<std::size_t>(engine_()) % count; }

private:
    std::mt19937 engine_;
};

Eigen::Vector3d backproject(const Intrinsics& level, double u, double v, double z)
{
    return {(u - level.cx) / level.fx * z, (v - level.cy) / level.fy * z, z};
}

// Unit vector at a random angle in [minDeg, maxDeg] from the unit vector n.
Eigen::Vector3d tilted(const Eigen::Vector3d& n, double minDeg, double maxDeg, Uniform& uniform)
{
    const double angle = uniform(minDeg, maxDeg) * std::numbers::pi / 180.;
    const double azimuth = uniform(0., 2. * std::numbers::pi);
    const Eigen::Vector3d axis =
        std::cos(azimuth) * n.unitOrthogonal() + std::sin(azimuth) * n.cross(n.unitOrthogonal());
    return Eigen::AngleAxisd(angle, axis) * n;
}

// Current and model maps of one level for which every association decision of icp_reduce at the
// given pose is far from its threshold, so that the device must count exactly the constructed
// valid points and inliers: inliers are at most 7 cm and outliers at least 20 cm apart (limit
// 10 cm), inlier normals differ by at most 10 deg and outliers by at least 35 deg (limit 20 deg),
// and projections land within 0.3 px of a pixel centre (0.2 px from rounding ties) or 0.1 to
// 0.4 px inside or outside the image bounds, which lie half a pixel beyond the border pixels.
struct AssociationCase {
    HostMaps current;
    HostMaps model;
    double validPoints = 0.;
    double inliers = 0.;
};

AssociationCase makeAssociationCase(const Intrinsics& level, const Eigen::Isometry3d& T_prev_camera, std::uint32_t seed)
{
    const float nan = std::nanf("");
    const int width = level.width;
    const int height = level.height;
    const auto pixel = [width](int x, int y) { return static_cast<std::size_t>(y * width + x); };
    Uniform uniform(seed);
    AssociationCase c{HostMaps(width, height), HostMaps(width, height), 0., 0.};
    const std::size_t pixels = c.model.pixels();

    // Model: a point near the ray of every pixel with a normal facing away from the camera;
    // some vertices and some normals invalid. (One random draw per statement: the evaluation
    // order of function arguments differs between compilers.)
    for (std::size_t j = 0; j < pixels; ++j) {
        const double u = static_cast<double>(j % static_cast<std::size_t>(width)) + uniform(-0.2, 0.2);
        const double v = static_cast<double>(j / static_cast<std::size_t>(width)) + uniform(-0.2, 0.2);
        c.model.setVertex(j, backproject(level, u, v, uniform(0.8, 3.)).cast<float>());
        c.model.setNormal(j, tilted(Eigen::Vector3d::UnitZ(), 0., 30., uniform).cast<float>());
        if (j % 11 == 0)
            c.model.setVertex(j, Eigen::Vector3f::Constant(nan));
        if (j % 13 == 0)
            c.model.setNormal(j, Eigen::Vector3f::Constant(nan));
    }

    // Current: points given in the model frame, mapped back with the inverse pose.
    const Eigen::Isometry3d currentFromModel = T_prev_camera.inverse();
    std::size_t i = 0;
    const auto setCurrent = [&](const Eigen::Vector3d& point, const Eigen::Vector3d& normal) {
        c.current.setVertex(i, (currentFromModel * point).cast<float>());
        c.current.setNormal(i, (currentFromModel.linear() * normal).cast<float>());
    };

    // Projections near the image bounds: a valid current point 1 to 3 cm behind a model point on
    // the ray through (u, v), placed at modelPixel. Inside the bounds, modelPixel is the pixel the
    // point is associated with. Outside the left and right bounds, it is the pixel that a bounds
    // check half a pixel too lax would read, the last one of the previous row or the first one of
    // the next row, so that such a check would count an inlier more. (Above and below the image,
    // a lax check would read outside the maps.)
    const auto addNearBound = [&](double u, double v, std::optional<std::size_t> modelPixel, bool inside) {
        const double z = uniform(0.8, 3.);
        const Eigen::Vector3d nm = tilted(Eigen::Vector3d::UnitZ(), 0., 30., uniform);
        if (modelPixel) {
            c.model.setVertex(*modelPixel, backproject(level, u, v, z).cast<float>());
            c.model.setNormal(*modelPixel, nm.cast<float>());
        }
        const double behind = uniform(0.01, 0.03);
        setCurrent(backproject(level, u, v, z + behind), tilted(nm, 0., 10., uniform));
        ++i;
        c.validPoints += 1.;
        c.inliers += inside ? 1. : 0.;
    };
    // One per row between the first and the last, cycling through: outside the left bound,
    // inside it, inside the right bound, outside it. The model pixels used are all different.
    for (int y = 1; y < height - 1; ++y) {
        const double v = y + uniform(-0.3, 0.3);
        const double offset = uniform(0.1, 0.4);
        if (y % 4 == 0)
            addNearBound(-0.5 - offset, v, pixel(width - 1, y - 1), false);
        else if (y % 4 == 1)
            addNearBound(-0.5 + offset, v, pixel(0, y), true);
        else if (y % 4 == 2)
            addNearBound(width - 0.5 - offset, v, pixel(width - 1, y), true);
        else
            addNearBound(width - 0.5 + offset, v, pixel(0, y + 1), false);
    }
    // Likewise one per column between the first and the last at the top and bottom bounds.
    for (int x = 1; x < width - 1; ++x) {
        const double u = x + uniform(-0.3, 0.3);
        const double offset = uniform(0.1, 0.4);
        if (x % 4 == 0)
            addNearBound(u, -0.5 - offset, std::nullopt, false);
        else if (x % 4 == 1)
            addNearBound(u, -0.5 + offset, pixel(x, 0), true);
        else if (x % 4 == 2)
            addNearBound(u, height - 0.5 - offset, pixel(x, height - 1), true);
        else
            addNearBound(u, height - 0.5 + offset, std::nullopt, false);
    }

    // All other current pixels: points near random interior model pixels, in eight categories.
    for (; i < pixels; ++i) {
        const int x = 1 + static_cast<int>(uniform.index(static_cast<std::size_t>(width - 2)));
        const int y = 1 + static_cast<int>(uniform.index(static_cast<std::size_t>(height - 2)));
        const std::size_t j = pixel(x, y);
        const Eigen::Vector3f vmf = c.model.vertex(j);
        const Eigen::Vector3f nmf = c.model.normal(j);
        const bool modelValid = !std::isnan(vmf.z()) && !std::isnan(nmf.x());
        const Eigen::Vector3d vm = modelValid ? Eigen::Vector3d(vmf.cast<double>()) : Eigen::Vector3d(0., 0., 1.5);
        const Eigen::Vector3d nm = modelValid ? Eigen::Vector3d(nmf.cast<double>()) : Eigen::Vector3d::UnitZ();
        const double u = x + uniform(-0.3, 0.3);
        const double v = y + uniform(-0.3, 0.3);

        Eigen::Vector3d point = backproject(level, u, v, vm.z() + uniform(0.01, 0.03));
        Eigen::Vector3d normal = tilted(nm, 0., 10., uniform);
        const std::size_t category = i % 8;
        if (category == 2)
            point = T_prev_camera * Eigen::Vector3d(0.1, 0.2, -1.); // negative current depth
        else if (category == 3)
            point = backproject(level, i % 2 == 0 ? -3. : width + 2., v, 1.5); // far outside the image
        else if (category == 4)
            point = backproject(level, u, v, vm.z() + uniform(0.2, 0.3)); // too far
        else if (category == 5)
            normal = tilted(nm, 35., 60., uniform); // normals too different

        setCurrent(point, normal);
        if (category == 0)
            c.current.setVertex(i, Eigen::Vector3f::Constant(nan));
        if (category == 1)
            c.current.setNormal(i, Eigen::Vector3f::Constant(nan));
        c.validPoints += category >= 3 ? 1. : 0.;
        c.inliers += category >= 6 && modelValid ? 1. : 0.;
    }
    return c;
}

// Index of A(i, j), i <= j, in the row-by-row upper triangle documented in icp_layout.h.
std::size_t upperTriangleIndex(int i, int j) { return static_cast<std::size_t>(6 * i - i * (i - 1) / 2 + (j - i)); }

// The reduction program with the largest work-group size up to maxWorkGroupSize that the device
// supports, built once per limit.
const cl::Program& icpProgram(int maxWorkGroupSize)
{
    static std::map<int, cl::Program> programs;
    if (const auto entry = programs.find(maxWorkGroupSize); entry != programs.end())
        return entry->second;
    const TrackingEnvironment& env = trackingEnvironment();
    return programs[maxWorkGroupSize] = Icp::buildProgram(env.context, env.device, kProgramOptions, maxWorkGroupSize);
}

// The largest power of two in [Icp::kMinWorkGroupSize, Icp::kMaxWorkGroupSize] within the device's
// work-group and work-item limits whose reduction array float[ICP_LAYOUT_SIZE][ICP_LOCAL_SUMS(size)]
// fits in its local memory; 0 if there is none.
int largestWorkGroupSizeWithinTheDeviceLimits(const cl::Device& device)
{
    const std::size_t maxWorkItems = std::min(device.getInfo<CL_DEVICE_MAX_WORK_GROUP_SIZE>(),
                                              device.getInfo<CL_DEVICE_MAX_WORK_ITEM_SIZES>()[0]);
    const cl_ulong localMemory = device.getInfo<CL_DEVICE_LOCAL_MEM_SIZE>();
    for (int size = Icp::kMaxWorkGroupSize; size >= Icp::kMinWorkGroupSize; size /= 2) {
        const auto workItems = static_cast<std::size_t>(size);
        if (workItems <= maxWorkItems && kIcpLayoutSize * ICP_LOCAL_SUMS(workItems) * sizeof(float) <= localMemory)
            return size;
    }
    return 0;
}

std::size_t kernelLimit(const cl::Program& program, const cl::Device& device)
{
    return cl::Kernel(program, "icp_reduce").getWorkGroupInfo<CL_KERNEL_WORK_GROUP_SIZE>(device);
}

// Icp::buildProgram starts at the largest size within the device's limits and goes below it only
// while the compiled kernel supports fewer work-items (test_icp_work_group_size.cpp checks the
// halving with a fake device). With a smaller maxWorkGroupSize, it builds the largest power of two
// up to that.
TEST(IcpProgram, HasTheLargestWorkGroupSizeWithinTheLimits)
{
    const TrackingEnvironment& env = trackingEnvironment();
    const int largest = largestWorkGroupSizeWithinTheDeviceLimits(env.device);
    ASSERT_GE(largest, Icp::kMinWorkGroupSize);
    const int size = Icp::workGroupSize(env.icp, env.device);
    EXPECT_GE(size, Icp::kMinWorkGroupSize);
    EXPECT_LE(size, largest);
    EXPECT_EQ(size & (size - 1), 0);
    EXPECT_LE(static_cast<std::size_t>(size), kernelLimit(env.icp, env.device));
    for (int larger = largest; larger > size; larger /= 2) {
        const cl::Program program = detail::buildIcpProgram(env.context, env.device, larger, kProgramOptions);
        EXPECT_LT(kernelLimit(program, env.device), static_cast<std::size_t>(larger)) << "ICP_WG " << larger;
    }
    for (int smaller = Icp::kMinWorkGroupSize; smaller <= size; smaller *= 2)
        EXPECT_EQ(Icp::workGroupSize(icpProgram(smaller), env.device), smaller);
    // Every device runs 64 work-items, the largest power of two up to 100.
    EXPECT_EQ(Icp::workGroupSize(icpProgram(100), env.device), 64);
    EXPECT_THROW(static_cast<void>(Icp::buildProgram(env.context, env.device, kProgramOptions, 32)),
                 std::invalid_argument);
}

// Parameter: ICP_WG. Sizes above the device's (IcpProgram checks that it is the largest the device
// runs) are skipped; every other one must be built as asked.
class IcpReductionTest : public ::testing::TestWithParam<int> {
protected:
    void SetUp() override
    {
        const int supported = Icp::workGroupSize(env.icp, env.device);
        if (GetParam() > supported)
            GTEST_SKIP() << "the device supports ICP_WG up to " << supported;
        ASSERT_EQ(Icp::workGroupSize(icpProgram(GetParam()), env.device), GetParam());
    }

    [[nodiscard]] Icp makeIcp(const Intrinsics& camera) const
    {
        return Icp(env.context, env.queue, icpProgram(GetParam()), camera, settings);
    }

    // The device's sums and step against the reference on one pyramid level of the camera's images.
    void expectMatchesReference(const Intrinsics& camera, int level, const Eigen::Isometry3d& pose,
                                std::uint32_t seed) const
    {
        const Intrinsics levelIntrinsics = camera.level(level);
        const AssociationCase c = makeAssociationCase(levelIntrinsics, pose, seed);
        Icp icp = makeIcp(camera);
        VertexNormalPyramid current(env.context, camera);
        VertexNormalPyramid model(env.context, camera);
        upload(env.queue, current.level(level), c.current);
        upload(env.queue, model.level(level), c.model);
        const IcpSums device = detail::IcpReduction::run(icp, current, model, level, pose);
        const IcpSums expected =
            reference::icpSums(c.current, c.model, levelIntrinsics, pose, settings.maxDistance, settings.maxAngleDeg);

        EXPECT_EQ(device[ICP_VALID], c.validPoints);
        EXPECT_EQ(expected[ICP_VALID], c.validPoints);
        EXPECT_EQ(device[ICP_INLIERS], c.inliers);
        EXPECT_EQ(expected[ICP_INLIERS], c.inliers);
        ASSERT_GT(c.inliers, 1000.);

        const IcpSystem a = IcpSystem::fromSums(device);
        const IcpSystem b = IcpSystem::fromSums(expected);
        EXPECT_LT((a.A - b.A).norm() / b.A.norm(), 1e-5);
        EXPECT_LT((a.b - b.b).norm() / b.b.norm(), 1e-5);
        EXPECT_NEAR(a.squaredResidualSum / b.squaredResidualSum, 1., 1e-5);
        EXPECT_NEAR(a.depthSum / b.depthSum, 1., 1e-6);

        const IcpSolver solver(settings.solver);
        const std::int64_t pixels = std::int64_t{levelIntrinsics.width} * levelIntrinsics.height;
        const IcpStep deviceStep = solver.solve(a, pixels);
        const IcpStep expectedStep = solver.solve(b, pixels);
        ASSERT_EQ(deviceStep.status, TrackingStatus::Ok);
        ASSERT_EQ(expectedStep.status, TrackingStatus::Ok);
        EXPECT_EQ(deviceStep.constrainedDirections, 6);
        EXPECT_LT((deviceStep.x - expectedStep.x).norm() / expectedStep.x.norm(), 1e-4);
    }

    const TrackingEnvironment& env = trackingEnvironment();
    // 200 x 150 and 100 x 75 pixels: neither is a multiple of the pixels per work-group. fx != fy,
    // so that mixing up the axes moves projections by tens of pixels.
    const Intrinsics intrinsics{160.f, 120.f, 99.5f, 74.5f, 200, 150};
    const IcpSettings settings{};
    // A small motion and one that turns every model normal (within 30 deg of the optical axis) by
    // at least 26 deg, more than the margins of the angle decisions: a kernel that compared the
    // unrotated current normals would misjudge most of the constructed correspondences.
    const std::array<Eigen::Isometry3d, 2> poses{motion({1., -2., 0.5}, 3., {0.03, -0.02, 0.04}),
                                                 motion(Eigen::Vector3d::UnitX(), 30., {0.03, -0.02, 0.04})};
};

// At perturbed poses, where b is far from zero.
TEST_P(IcpReductionTest, MatchesReference)
{
    std::uint32_t seed = 100;
    for (std::size_t p = 0; p < poses.size(); ++p) {
        for (int level = 0; level < 2; ++level) {
            SCOPED_TRACE("pose " + std::to_string(p) + ", level " + std::to_string(level));
            expectMatchesReference(intrinsics, level, poses[p], seed++);
        }
    }
}

// 640 x 480 pixels need more work-groups of 8 pixels per work-item than the 256 the reduction is
// limited to as long as ICP_WG < 256: at ICP_WG 64, 600 groups, so each work-item sums about 19.
TEST_P(IcpReductionTest, MatchesReferenceWithTheMaximumNumberOfWorkGroups)
{
    expectMatchesReference(Intrinsics{500.f, 400.f, 319.5f, 239.5f, 640, 480}, 0, poses[0], 200);
}

// One inlier and one valid outlier in an otherwise invalid image: every entry of the sums is the
// documented term of the inlier.
TEST_P(IcpReductionTest, SinglePixelFollowsTheLayout)
{
    HostMaps currentMaps(intrinsics.width, intrinsics.height);
    HostMaps modelMaps(intrinsics.width, intrinsics.height);
    const std::size_t target = 60 * 200 + 120;
    const Eigen::Vector3f v = backproject(intrinsics, 120.1, 59.8, 1.1).cast<float>();
    const Eigen::Vector3f vm = v + Eigen::Vector3f(0.01f, -0.02f, 0.03f);
    const Eigen::Vector3f nm = Eigen::Vector3f(0.2f, -0.3f, 0.93f).normalized();
    modelMaps.setVertex(target, vm);
    modelMaps.setNormal(target, nm);
    currentMaps.setVertex(1234, v);
    currentMaps.setNormal(1234, Eigen::Vector3f(0.25f, -0.28f, 0.92f).normalized());
    currentMaps.setVertex(77, v * 1.5f); // projects onto the same model pixel, 0.5 m away
    currentMaps.setNormal(77, nm);
    Icp icp = makeIcp(intrinsics);
    VertexNormalPyramid current(env.context, intrinsics);
    VertexNormalPyramid model(env.context, intrinsics);
    upload(env.queue, current.level(0), currentMaps);
    upload(env.queue, model.level(0), modelMaps);

    const IcpSums sums = detail::IcpReduction::run(icp, current, model, 0, Eigen::Isometry3d::Identity());

    const Eigen::Vector3d vd = v.cast<double>();
    const Eigen::Vector3d nmd = nm.cast<double>();
    const double r = nmd.dot(vm.cast<double>() - vd);
    Vector6d J;
    J << vd.cross(nmd), nmd;
    const auto expectClose = [&](std::size_t index, double expected) {
        EXPECT_NEAR(sums[index], expected, 1e-6 * std::max(1., std::abs(expected))) << "entry " << index;
    };
    for (int i = 0; i < 6; ++i) {
        for (int j = i; j < 6; ++j)
            expectClose(upperTriangleIndex(i, j), J(i) * J(j));
        expectClose(ICP_B + static_cast<std::size_t>(i), J(i) * r);
    }
    expectClose(ICP_RESIDUAL_SQUARED, r * r);
    EXPECT_EQ(sums[ICP_INLIERS], 1.);
    expectClose(ICP_DEPTH, vd.z());
    EXPECT_EQ(sums[ICP_VALID], 2.);
}

TEST_P(IcpReductionTest, IsBitwiseDeterministic)
{
    Icp icp = makeIcp(intrinsics);
    VertexNormalPyramid current(env.context, intrinsics);
    VertexNormalPyramid model(env.context, intrinsics);
    const AssociationCase c = makeAssociationCase(intrinsics, poses[0], 7);
    upload(env.queue, current.level(0), c.current);
    upload(env.queue, model.level(0), c.model);
    const IcpSums first = detail::IcpReduction::run(icp, current, model, 0, poses[0]);
    for (int run = 0; run < 5; ++run) {
        const IcpSums again = detail::IcpReduction::run(icp, current, model, 0, poses[0]);
        EXPECT_EQ(std::memcmp(first.data(), again.data(), sizeof(first)), 0) << "run " << run;
    }
}

INSTANTIATE_TEST_SUITE_P(WorkGroupSizes, IcpReductionTest, ::testing::Values(64, 128, 256),
                         [](const ::testing::TestParamInfo<int>& size) { return std::to_string(size.param); });

// Like the components of the pipeline, the ICP and the pyramids check their arguments.
TEST(Icp, ChecksItsArguments)
{
    const TrackingEnvironment& env = trackingEnvironment();
    const Intrinsics intrinsics{160.f, 120.f, 99.5f, 74.5f, 200, 150};
    const auto makeIcp = [&](const cl::Program& program, const Intrinsics& camera, const IcpSettings& settings) {
        return Icp(env.context, env.queue, program, camera, settings);
    };
    try {
        static_cast<void>(makeIcp(openclEnvironment().programs.raycaster, intrinsics, {}));
        FAIL() << "the ICP accepted the program of the raycaster";
    } catch (const gpu::Error& error) {
        EXPECT_EQ(error.code(), CL_INVALID_KERNEL_NAME);
        EXPECT_EQ(std::string(error.what()).rfind("setting up the ICP: clCreateKernel failed", 0), 0u) << error.what();
    }

    Intrinsics noFocalLength = intrinsics;
    noFocalLength.fy = 0.f;
    EXPECT_THROW(static_cast<void>(makeIcp(env.icp, noFocalLength, {})), std::invalid_argument);
    IcpSettings noIterations;
    noIterations.iterations[0] = 0;
    EXPECT_THROW(static_cast<void>(makeIcp(env.icp, intrinsics, noIterations)), std::invalid_argument);
    IcpSettings negativeIterations;
    negativeIterations.iterations[2] = -1;
    EXPECT_THROW(static_cast<void>(makeIcp(env.icp, intrinsics, negativeIterations)), std::invalid_argument);
    for (const float distance : {0.f, std::nanf(""), std::numeric_limits<float>::infinity()}) {
        IcpSettings invalidDistance;
        invalidDistance.maxDistance = distance;
        EXPECT_THROW(static_cast<void>(makeIcp(env.icp, intrinsics, invalidDistance)), std::invalid_argument)
            << distance;
    }
    IcpSettings obtuseAngle;
    obtuseAngle.maxAngleDeg = 91.f;
    EXPECT_THROW(static_cast<void>(makeIcp(env.icp, intrinsics, obtuseAngle)), std::invalid_argument);
    for (const double update : {-1e-5, std::numeric_limits<double>::infinity(), std::nan("")}) {
        IcpSettings invalidUpdate;
        invalidUpdate.minUpdate = update;
        EXPECT_THROW(static_cast<void>(makeIcp(env.icp, intrinsics, invalidUpdate)), std::invalid_argument) << update;
    }

    // The rules of the solver, NaN included
    const auto expectRejected = [&](const char* name, const auto& change) {
        IcpSettings invalid;
        change(invalid.solver);
        EXPECT_THROW(static_cast<void>(makeIcp(env.icp, intrinsics, invalid)), std::invalid_argument) << name;
    };
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double infinity = std::numeric_limits<double>::infinity();
    for (const double value : {-0.1, 1., nan})
        expectRejected("degeneracyThreshold", [&](IcpSolverSettings& s) { s.degeneracyThreshold = value; });
    expectRejected("minInliers", [](IcpSolverSettings& s) { s.minInliers = 0; });
    for (const double value : {-0.1, 1.1, nan}) {
        expectRejected("minInlierFraction", [&](IcpSolverSettings& s) { s.minInlierFraction = value; });
        expectRejected("minInlierRatio", [&](IcpSolverSettings& s) { s.minInlierRatio = value; });
    }
    for (const double value : {0., infinity, nan})
        expectRejected("maxTranslation", [&](IcpSolverSettings& s) { s.maxTranslation = value; });
    for (const double value : {0., 180.5, nan})
        expectRejected("maxRotationDeg", [&](IcpSolverSettings& s) { s.maxRotationDeg = value; });
    IcpSettings limits;
    limits.solver = {.degeneracyThreshold = 0.,
                     .minInliers = 1,
                     .minInlierFraction = 1.,
                     .maxTranslation = 1e3,
                     .maxRotationDeg = 180.,
                     .minInlierRatio = 1.};
    EXPECT_NO_THROW(static_cast<void>(makeIcp(env.icp, intrinsics, limits)));

    // The smallest image of the pyramid has 1 x 1 pixels on level kPyramidLevels - 1
    EXPECT_THROW(VertexNormalPyramid(env.context, Intrinsics{10.f, 10.f, 1.5f, 1.5f, 4, 3}), std::invalid_argument);
    EXPECT_THROW(VertexNormalPyramid(env.context, Intrinsics{10.f, 10.f, 1.5f, 1.5f, 0, 4}), std::invalid_argument);
    EXPECT_NO_THROW(VertexNormalPyramid(env.context, Intrinsics{10.f, 10.f, 1.5f, 1.5f, 4, 4}));

    Icp icp = makeIcp(env.icp, intrinsics, {});
    const VertexNormalPyramid fitting(env.context, intrinsics);
    const VertexNormalPyramid narrower(env.context, Intrinsics{160.f, 120.f, 99.5f, 74.5f, 196, 150});
    EXPECT_THROW(static_cast<void>(detail::IcpReduction::run(icp, fitting, narrower, 0, Eigen::Isometry3d::Identity())),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(icp.track(narrower, fitting, Eigen::Isometry3d::Identity())), std::invalid_argument);
    for (const int level : {-1, kPyramidLevels})
        EXPECT_THROW(
            static_cast<void>(detail::IcpReduction::run(icp, fitting, fitting, level, Eigen::Isometry3d::Identity())),
            std::invalid_argument)
            << level;
}

} // namespace
} // namespace kinfu::test
