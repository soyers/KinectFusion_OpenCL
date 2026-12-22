// The solver of the ICP on the device (icp_solve), which computes in float, against the solver on the
// host (IcpSolver and applyIncrement), which computes in double, on the normal equations of scenes with
// exact correspondences and on random ones.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <numbers>
#include <random>
#include <span>
#include <vector>

#include <Eigen/QR>
#include <gtest/gtest.h>

#include "gpu/kernel_arguments.hpp"
#include "icp_solver.hpp"
#include "kernels/icp_layout.h"
#include "kinfu/gpu/buffer.hpp"
#include "kinfu/icp.hpp"
#include "normal_sampler.hpp"
#include "point_scenes.hpp"
#include "se3.hpp"
#include "tracking_environment.hpp"

namespace kinfu::test {
namespace {

// Pixels of the pyramid level that the systems stand in for: 1 % of them is the minimum of 64 inliers.
constexpr std::int64_t kPixels = 6400;
constexpr float kMinInliers = 64.f;
const Eigen::Isometry3d kTruth = motion({3., -4., 2.}, 5.4, {0.04, -0.03, 0.05});

// The sums that IcpSystem::fromSums unpacks to system
IcpSums sumsOf(const IcpSystem& system)
{
    IcpSums sums{};
    std::size_t k = ICP_A;
    for (Eigen::Index i = 0; i < 6; ++i) {
        for (Eigen::Index j = i; j < 6; ++j)
            sums[k++] = system.A(i, j);
        sums[ICP_B + static_cast<std::size_t>(i)] = system.b(i);
    }
    sums[ICP_RESIDUAL_SQUARED] = system.squaredResidualSum;
    sums[ICP_INLIERS] = system.inliers;
    sums[ICP_DEPTH] = system.depthSum;
    sums[ICP_VALID] = system.validPoints;
    return sums;
}

class IcpSolveTest : public ::testing::Test {
protected:
    void start(const Eigen::Isometry3d& pose) { start_(cl::EnqueueArgs(queue_, 1), gpu::toFloat16(pose), state_); }

    // Runs icp_solve on level with the normal equations of system, spread over the partial sums of
    // more work-groups than the kernel has work-items.
    void solve(const IcpSystem& system, int level = 0, double minUpdate = IcpSettings{}.minUpdate)
    {
        std::vector<float> partialSums(ICP_LAYOUT_SIZE * groups_);
        const IcpSums sums = sumsOf(system);
        for (std::size_t k = 0; k < sums.size(); ++k) {
            partialSums[k] = static_cast<float>(0.5 * sums[k]);
            partialSums[(groups_ / 2) * ICP_LAYOUT_SIZE + k] = static_cast<float>(0.25 * sums[k]);
            partialSums[(groups_ - 1) * ICP_LAYOUT_SIZE + k] = static_cast<float>(0.25 * sums[k]);
        }
        gpu::upload(queue_, partialSums_, std::span<const float>(partialSums));
        solve_(cl::EnqueueArgs(queue_, workGroupSize_, workGroupSize_), partialSums_, static_cast<cl_uint>(groups_),
               level, kMinInliers, static_cast<float>(settings.degeneracyThreshold),
               static_cast<float>(minUpdate), state_);
    }

    [[nodiscard]] IcpState state() const { return gpu::download<IcpState>(queue_, state_)[0]; }

    const TrackingEnvironment& env = trackingEnvironment();
    const IcpSolverSettings settings{};

private:
    cl::CommandQueue queue_ = env.queue;
    const cl::NDRange workGroupSize_{static_cast<std::size_t>(Icp::workGroupSize(env.icp, env.device))};
    const std::size_t groups_ = 2 * workGroupSize_[0] + 3;
    cl::KernelFunctor<cl_float16, cl::Buffer> start_{env.icp, "icp_start"};
    cl::KernelFunctor<cl::Buffer, cl_uint, cl_int, cl_float, cl_float, cl_float, cl::Buffer> solve_{env.icp,
                                                                                                    "icp_solve"};
    cl::Buffer partialSums_{env.context, CL_MEM_READ_ONLY, ICP_LAYOUT_SIZE * groups_ * sizeof(float)};
    cl::Buffer state_{env.context, CL_MEM_READ_WRITE, sizeof(IcpState)};
};

// Gauss-Newton on scenes with exact correspondences, whose normal equations are computed at the pose
// that the device has reached: every step is that of the host up to the rounding of float, which the
// condition of the scene amplifies. The noisy plane and the weakly constrained scene pin the
// degeneracy threshold from both sides (see test_icp_solver.cpp). The bounds are about three times the
// largest differences measured, 3.4e-7 m and 4.4e-5 deg on the integrated GPU, both in the first step
// (19 cm and 5.4 deg) of the weakly constrained scene.
TEST_F(IcpSolveTest, StepsLikeTheHostSolver)
{
    struct Case {
        const char* name;
        PointScene scene;
        int constrainedDirections;
    };
    const IcpSolver solver(settings);
    for (const Case& c :
         {Case{"plane and spheres", planeAndSpheres(), 6}, Case{"weakly constrained", weaklyConstrainedScene(), 6},
          Case{"noisy plane", noisyPlane(), 3}}) {
        SCOPED_TRACE(c.name);
        start(Eigen::Isometry3d::Identity());
        Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
        for (int iteration = 0; iteration < 6; ++iteration) {
            const IcpSystem system = exactSystem(c.scene, kTruth, pose);
            const IcpStep expected = solver.solve(system, kPixels);
            solve(system, 0, 0.);
            const IcpState actual = state();
            ASSERT_EQ(actual.status, ICP_OK);
            ASSERT_EQ(actual.iterations[0], iteration + 1);
            EXPECT_EQ(actual.constrainedDirections, c.constrainedDirections);
            EXPECT_EQ(expected.constrainedDirections, c.constrainedDirections);
            EXPECT_NEAR(actual.minEigenvalueRatio, expected.minEigenvalueRatio, 1e-6);
            const PoseError error = poseError(poseOf(actual), applyIncrement(expected.x, pose));
            std::cout << c.name << ", iteration " << iteration << ": step " << expected.displacement << " m, error "
                      << error.translation << " m, " << error.rotationDeg << " deg\n";
            EXPECT_LT(error.translation, 1e-6);
            EXPECT_LT(error.rotationDeg, 1.5e-4);
            pose = poseOf(actual);
        }
    }
}

// Random normal equations A_s = Q diag(lambda) Q^T with eigenvalue ratios down to 1e-6, clear of the
// degeneracy threshold, for steps of 3 cm in a random direction, scaled with random depths and numbers
// of inliers: the device leaves out the same eigen-directions as the host and takes the same step, up to
// the rounding of float amplified by the condition of the directions that it updates (relative error
// over that condition at most 2.3e-7, a few roundings of float; bound about twice that). In the last 40
// systems two or three of the eigenvalues are equal.
TEST_F(IcpSolveTest, SolvesRandomSystemsLikeTheHostSolver)
{
    constexpr double kStep = 0.03;
    const IcpSolver solver(settings);
    synthetic::NormalSampler normal(11);
    std::mt19937 engine(12);
    const auto uniform = [&engine](double low, double high) {
        return low + (high - low) * (static_cast<double>(engine()) + 0.5) / 4294967296.;
    };
    double largestError = 0.;
    for (int run = 0; run < 240; ++run) {
        Matrix6d samples;
        for (Eigen::Index i = 0; i < samples.size(); ++i)
            samples(i) = normal();
        const Matrix6d q = Eigen::HouseholderQR<Matrix6d>(samples).householderQ();
        Vector6d ratios;
        ratios(0) = 1.;
        for (Eigen::Index i = 1; i < 6; ++i) {
            do {
                ratios(i) = std::pow(10., uniform(-6., 0.));
            } while (std::abs(ratios(i) / settings.degeneracyThreshold - 1.) < 0.05);
        }
        if (run >= 200)
            ratios(1) = ratios(0);
        if (run >= 220)
            ratios(2) = ratios(0);
        Vector6d step;
        for (Eigen::Index i = 0; i < 6; ++i)
            step(i) = normal();
        step *= kStep / step.norm();
        const double depth = uniform(0.5, 3.);
        const double inliers = std::round(std::pow(10., uniform(2., 5.5)));
        Vector6d scale;
        scale << depth, depth, depth, 1., 1., 1.;

        IcpSystem system{};
        const Matrix6d scaledA = q * ratios.asDiagonal() * q.transpose();
        system.A = inliers * (scale.asDiagonal() * scaledA * scale.asDiagonal());
        system.b = inliers * scale.cwiseProduct(scaledA * step);
        system.inliers = system.validPoints = inliers;
        system.depthSum = depth * inliers;

        const IcpStep expected = solver.solve(system, kPixels);
        ASSERT_EQ(expected.status, TrackingStatus::Ok);
        start(Eigen::Isometry3d::Identity());
        solve(system);
        const IcpState actual = state();
        ASSERT_EQ(actual.status, ICP_OK) << "run " << run;
        EXPECT_EQ(actual.constrainedDirections, expected.constrainedDirections) << "run " << run;
        EXPECT_NEAR(actual.minEigenvalueRatio, expected.minEigenvalueRatio, 1e-6) << "run " << run;
        const PoseError error = poseError(poseOf(actual), applyIncrement(expected.x, Eigen::Isometry3d::Identity()));
        const double smallestUpdated =
            ratios.unaryExpr([&](double r) { return r > settings.degeneracyThreshold ? r : 1.; }).minCoeff();
        const double displacementError = error.translation + depth * error.rotationDeg * std::numbers::pi / 180.;
        EXPECT_TRUE(std::isfinite(displacementError)) << "run " << run;
        largestError = std::max(largestError, displacementError * smallestUpdated / kStep);
    }
    std::cout << "largest relative error of a step, over the condition of its directions: " << largestError << '\n';
    EXPECT_LT(largestError, 5e-7);
}

// With equal diagonal entries the denominator of the Jacobi tangent depends on the coupling alone.
// Its square can underflow even when the device keeps subnormal numbers.
TEST_F(IcpSolveTest, SolvesEqualDiagonalsWithTinyCouplings)
{
    const IcpSolver solver(settings);
    for (const int equal : {2, 3}) {
        SCOPED_TRACE(equal);
        for (const double coupling : {1e-20, -1e-23, 1e-30}) {
            SCOPED_TRACE(coupling);
            IcpSystem system{};
            system.inliers = system.validPoints = system.depthSum = 128.;
            system.A.setZero();
            system.A.diagonal() << 8., 8., 6., 4., 2., 1.;
            system.A(0, 1) = system.A(1, 0) = coupling;
            if (equal == 3) {
                system.A(2, 2) = 8.;
                system.A(1, 2) = system.A(2, 1) = -coupling;
            }
            system.b << 0.08, -0.16, 0.04, 0.08, -0.02, 0.01;
            const IcpStep expected = solver.solve(system, kPixels);
            ASSERT_EQ(expected.status, TrackingStatus::Ok);
            start(Eigen::Isometry3d::Identity());
            solve(system);
            const IcpState actual = state();
            ASSERT_EQ(actual.status, ICP_OK);
            EXPECT_EQ(actual.openLevels, ICP_LEVELS);
            EXPECT_EQ(actual.constrainedDirections, expected.constrainedDirections);
            EXPECT_NEAR(actual.minEigenvalueRatio, expected.minEigenvalueRatio, 1e-6);
            const Eigen::Isometry3d pose = applyIncrement(expected.x, Eigen::Isometry3d::Identity());
            EXPECT_TRUE(poseOf(actual).matrix().isApprox(pose.matrix(), 1e-7));
        }
    }
}

// Finite sums can still overflow in float. A non-finite eigenvalue must not look like a direction
// below the threshold, and an overflowing step must not change the pose.
TEST_F(IcpSolveTest, DivergesOnOverflow)
{
    // The system couples the coordinates first and first + 1
    const auto expectDiverged = [&](const char* name, double depth, double diagonal, double coupling, double rhs,
                                    Eigen::Index first = 0) {
        SCOPED_TRACE(name);
        IcpSystem system{};
        system.inliers = system.validPoints = 128.;
        system.depthSum = system.inliers * depth;
        system.A.setZero();
        system.A(first, first) = system.A(first + 1, first + 1) = diagonal;
        system.A(first, first + 1) = system.A(first + 1, first) = coupling;
        system.b.setZero();
        system.b(first) = rhs;
        start(kTruth);
        const IcpState before = state();
        solve(system);
        const IcpState after = state();
        EXPECT_EQ(after.status, ICP_DIVERGED);
        EXPECT_EQ(after.openLevels, 0);
        EXPECT_EQ(after.minEigenvalueRatio, 0.f);
        EXPECT_EQ(after.constrainedDirections, 0);
        EXPECT_EQ(std::memcmp(before.pose, after.pose, sizeof(before.pose)), 0);
    };
    expectDiverged("infinite eigenvalue", 1e-20, 1., 0., 0.);
    expectDiverged("NaN in Jacobi rotation", 1e-20, 1., 1., 0.);
    expectDiverged("scaled rhs without constraints", 1e-10, 0., 0., 1e30);
    expectDiverged("scaled solution", 1., 1e-30, 0., 1e10);
    // A translation, whose pose is finite: only the displacement overflows
    expectDiverged("squared displacement", 1., 1., 0., 1e20, 3);
    expectDiverged("rotation increment", 1e-22, 1e-30, 0., 1e10);
    expectDiverged("second cross product", 1e-10, 1e-20, 0., 1.);
}

// The statuses of IcpSolver: too few inliers before anything else, then sums that are not finite and a
// solution that is not. Both end the tracking of the frame at the pose that it had reached.
TEST_F(IcpSolveTest, FailsLikeTheHostSolver)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float infinity = std::numeric_limits<float>::infinity();
    const IcpSystem valid = exactSystem(planeAndSpheres(), kTruth, Eigen::Isometry3d::Identity());
    const auto changed = [&valid](const auto& change) {
        IcpSystem system = valid;
        change(system);
        return system;
    };
    struct Case {
        const char* name;
        IcpSystem system;
        TrackingStatus status;
    };
    const IcpSolver solver(settings);
    for (const Case& c :
         {Case{"64 inliers", changed([](IcpSystem& s) { s.inliers = 64.; }), TrackingStatus::Ok},
          Case{"63 inliers", changed([](IcpSystem& s) { s.inliers = 63.; }), TrackingStatus::NotEnoughCorrespondences},
          Case{"63 inliers, NaN in b", changed([nan](IcpSystem& s) { s.inliers = 63., s.b(1) = nan; }),
               TrackingStatus::NotEnoughCorrespondences},
          Case{"NaN inliers", changed([nan](IcpSystem& s) { s.inliers = nan; }),
               TrackingStatus::NotEnoughCorrespondences},
          Case{"NaN in A", changed([nan](IcpSystem& s) { s.A(2, 3) = s.A(3, 2) = nan; }), TrackingStatus::Diverged},
          Case{"infinity in b", changed([infinity](IcpSystem& s) { s.b(4) = infinity; }), TrackingStatus::Diverged},
          Case{"NaN depth", changed([nan](IcpSystem& s) { s.depthSum = nan; }), TrackingStatus::Diverged},
          Case{"no depth", changed([](IcpSystem& s) { s.depthSum = 0.; }), TrackingStatus::Diverged}}) {
        SCOPED_TRACE(c.name);
        EXPECT_EQ(solver.solve(c.system, kPixels).status, c.status);
        start(kTruth);
        solve(valid, 2);
        const IcpState before = state();
        ASSERT_EQ(before.status, ICP_OK);
        ASSERT_GT(before.minEigenvalueRatio, 0.f);
        ASSERT_GT(before.constrainedDirections, 0);
        solve(c.system, 1);
        const IcpState after = state();
        if (c.status == TrackingStatus::Ok) {
            EXPECT_EQ(after.status, ICP_OK);
            continue;
        }
        EXPECT_EQ(after.status, c.status == TrackingStatus::Diverged ? ICP_DIVERGED : ICP_NOT_ENOUGH_CORRESPONDENCES);
        EXPECT_EQ(after.openLevels, 0);
        EXPECT_EQ(after.iterations[1], 1);
        EXPECT_EQ(after.minEigenvalueRatio, 0.f);
        EXPECT_EQ(after.constrainedDirections, 0);
        EXPECT_EQ(std::memcmp(before.pose, after.pose, sizeof(before.pose)), 0);

        // No iteration on a later level goes on after the failure
        solve(valid);
        const IcpState later = state();
        EXPECT_EQ(std::memcmp(&after, &later, sizeof(after)), 0);
    }
}

// Normal equations without any constraint, whose largest eigenvalue is 0, move nothing.
TEST_F(IcpSolveTest, KeepsThePoseWithoutAnyConstraint)
{
    IcpSums sums{};
    sums[ICP_INLIERS] = sums[ICP_DEPTH] = sums[ICP_VALID] = 1000.;
    const IcpSystem system = IcpSystem::fromSums(sums);
    EXPECT_EQ(IcpSolver(settings).solve(system, kPixels).constrainedDirections, 0);
    start(kTruth);
    const IcpState before = state();
    solve(system);
    const IcpState after = state();
    EXPECT_EQ(after.status, ICP_OK);
    EXPECT_EQ(after.constrainedDirections, 0);
    EXPECT_EQ(after.minEigenvalueRatio, 0.f);
    EXPECT_EQ(std::memcmp(before.pose, after.pose, sizeof(before.pose)), 0);
}

// A level ends with the first update below minUpdate: its remaining iterations change nothing, those of
// the next level run.
TEST_F(IcpSolveTest, EndsALevelOnce)
{
    const IcpSystem atTruth = exactSystem(planeAndSpheres(), kTruth, kTruth);
    const IcpSystem away = exactSystem(planeAndSpheres(), kTruth, Eigen::Isometry3d::Identity());
    start(Eigen::Isometry3d::Identity());
    solve(away, 2);
    IcpState last = state();
    EXPECT_EQ(last.openLevels, ICP_LEVELS);
    solve(atTruth, 2);
    last = state();
    EXPECT_EQ(last.openLevels, 2);
    EXPECT_EQ(last.iterations[2], 2);

    solve(away, 2);
    const IcpState afterTheEnd = state();
    EXPECT_EQ(std::memcmp(&last, &afterTheEnd, sizeof(last)), 0);

    solve(away, 1);
    last = state();
    EXPECT_EQ(last.openLevels, 2);
    EXPECT_EQ(last.iterations[2], 2);
    EXPECT_EQ(last.iterations[1], 1);
    EXPECT_EQ(last.iterations[0], 0);
}

} // namespace
} // namespace kinfu::test
