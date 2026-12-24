#include "kinfu/icp.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "camera.hpp"
#include "embedded_kernels.hpp"
#include "gpu/kernel_arguments.hpp"
#include "gpu/launch.hpp"
#include "gpu/program.hpp"
#include "icp_checks.hpp"
#include "icp_program.hpp"
#include "kernels/icp_layout.h"
#include "kinfu/gpu/buffer.hpp"
#include "kinfu/gpu/error.hpp"
#include "kinfu/pose.hpp"

namespace kinfu {
namespace {

// The kernels that run in work-groups of ICP_WG work-items (kernels/icp.cl)
constexpr const char* kReduceKernel = "icp_reduce";
constexpr const char* kSolveKernel = "icp_solve";

static_assert(ICP_LEVELS == kPyramidLevels);
// icp_reduce writes the sums of a work-group with one work-item each.
static_assert(Icp::kMinWorkGroupSize >= ICP_LAYOUT_SIZE);
// The host reads the struct that the kernels write: no padding, whatever the compiler
static_assert(sizeof(IcpState) == 4 * (12 + 1 + 1 + ICP_LEVELS + ICP_LAYOUT_SIZE + 1 + 1));

// Work-groups of the reduction of a level: about 8 pixels per work-item, at most 256 groups.
// Enough parallelism for an integrated GPU while icp_solve adds up only a few thousand partial
// sums. It depends on the problem size only, not on the device's compute units, so the
// summation order and with it the result are reproducible.
int reductionGroups(int pixels, int workGroupSize)
{
    constexpr int kPixelsPerWorkItem = 8;
    constexpr int kMaxGroups = 256;
    const int pixelsPerGroup = workGroupSize * kPixelsPerWorkItem;
    return std::clamp((pixels + pixelsPerGroup - 1) / pixelsPerGroup, 1, kMaxGroups);
}

// Whether the device can run the reduction in work-groups of the given size: within its work-group
// and work-item limits, and with the reduction array in its local memory.
bool deviceSupports(const cl::Device& device, int workGroupSize)
{
    const auto workItems = static_cast<std::size_t>(workGroupSize);
    return workItems <= device.getInfo<CL_DEVICE_MAX_WORK_GROUP_SIZE>() &&
           workItems <= device.getInfo<CL_DEVICE_MAX_WORK_ITEM_SIZES>()[0] &&
           ICP_LAYOUT_SIZE * ICP_LOCAL_SUMS(workItems) * sizeof(float) <= device.getInfo<CL_DEVICE_LOCAL_MEM_SIZE>();
}

// The number of work-items that both compiled kernels with work-groups of ICP_WG support on the device
std::size_t compiledLimit(const cl::Program& program, const cl::Device& device)
{
    return std::min(cl::Kernel(program, kReduceKernel).getWorkGroupInfo<CL_KERNEL_WORK_GROUP_SIZE>(device),
                    cl::Kernel(program, kSolveKernel).getWorkGroupInfo<CL_KERNEL_WORK_GROUP_SIZE>(device));
}

// The work-group size that the compiled kernels require (ICP_WG), checked against the assumptions of
// the reduction and the limits of the compiled kernels on the device.
int compiledWorkGroupSize(const cl::Program& program, const cl::Device& device)
{
    const std::size_t size =
        cl::Kernel(program, kReduceKernel).getWorkGroupInfo<CL_KERNEL_COMPILE_WORK_GROUP_SIZE>(device)[0];
    if (size < ICP_LAYOUT_SIZE || (size & (size - 1)) != 0)
        throw std::invalid_argument("Icp: ICP_WG must be a power of two of at least " +
                                    std::to_string(ICP_LAYOUT_SIZE));
    if (size > compiledLimit(program, device))
        throw std::invalid_argument("Icp: the program was built with ICP_WG=" + std::to_string(size) +
                                    ", which the compiled kernel does not support on " +
                                    device.getInfo<CL_DEVICE_NAME>() + "; build it with Icp::buildProgram");
    return static_cast<int>(size);
}

// The rules of the solver; every test is written so that NaN fails it
void validate(const IcpSolverSettings& solver)
{
    // In float, like the kernel compares it: a threshold of 1 leaves every direction out
    if (!(solver.degeneracyThreshold >= 0. && static_cast<float>(solver.degeneracyThreshold) < 1.f))
        throw std::invalid_argument("Icp: the degeneracy threshold must be in [0, 1)");
    if (!(solver.minInliers >= 1 && solver.minInlierFraction >= 0. && solver.minInlierFraction <= 1.))
        throw std::invalid_argument("Icp: a level needs at least one inlier, and a fraction of its pixels in [0, 1]");
    if (!(solver.maxTranslation > 0. && std::isfinite(solver.maxTranslation) && solver.maxRotationDeg > 0. &&
          solver.maxRotationDeg <= 180.))
        throw std::invalid_argument("Icp: the plausible motion must be a positive, finite translation and a rotation "
                                    "of (0, 180] degrees");
    if (!(solver.minInlierRatio >= 0. && solver.minInlierRatio <= 1.))
        throw std::invalid_argument("Icp: the inlier ratio must be in [0, 1]");
}

// The pose of state, whose rotation has the rounding of float, as a rigid transformation in double
Eigen::Isometry3d poseOf(const IcpState& state)
{
    using Rows = Eigen::Matrix<float, 3, 4, Eigen::RowMajor>;
    const Eigen::Matrix<double, 3, 4> rows = Eigen::Map<const Rows>(state.pose).cast<double>();
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.linear() = nearestRotation(rows.leftCols<3>());
    pose.translation() = rows.col(3);
    return pose;
}

const IcpSettings& validated(const IcpSettings& settings)
{
    if (settings.iterations[0] < 1 || std::ranges::any_of(settings.iterations, [](int n) { return n < 0; }))
        throw std::invalid_argument("Icp: level 0 needs at least one iteration, no level a negative number");
    if (!(settings.maxDistance > 0.f && std::isfinite(settings.maxDistance) && settings.maxAngleDeg > 0.f &&
          settings.maxAngleDeg <= 90.f))
        throw std::invalid_argument("Icp: invalid correspondence thresholds");
    if (!(settings.minUpdate >= 0. && std::isfinite(settings.minUpdate)))
        throw std::invalid_argument("Icp: the update that ends a level must be non-negative and finite");
    validate(settings.solver);
    return settings;
}

// The result of the tracking that started at initialGuess and ended with state
IcpResult resultOf(const IcpState& state, const Eigen::Isometry3d& initialGuess, const IcpSolverSettings& solver)
{
    const double inliers = state.sums[ICP_INLIERS];
    const double validPoints = state.sums[ICP_VALID];
    IcpStatistics statistics;
    std::ranges::copy(state.iterations, statistics.iterations.begin());
    statistics.inliers = std::llround(inliers);
    statistics.validPoints = std::llround(validPoints);
    statistics.rmse = inliers > 0. ? std::sqrt(state.sums[ICP_RESIDUAL_SQUARED] / inliers) : 0.;
    statistics.minEigenvalueRatio = state.minEigenvalueRatio;
    statistics.constrainedDirections = state.constrainedDirections;
    if (state.status != ICP_OK)
        return {state.status == ICP_DIVERGED ? TrackingStatus::Diverged : TrackingStatus::NotEnoughCorrespondences,
                initialGuess, statistics};
    statistics.converged = state.openLevels == 0;

    // The last iteration ran on level 0, where one always runs, and reduced at the pose before its
    // update: the motion rule judges the final pose, the inlier rule the last reduction.
    const Eigen::Isometry3d pose = poseOf(state);
    const TrackingStatus status = checkPlausibility(solver, pose, inliers, validPoints);
    return {status, status == TrackingStatus::Ok ? pose : initialGuess, statistics};
}

} // namespace

cl::Program detail::buildIcpProgram(const cl::Context& context, const cl::Device& device, int workGroupSize,
                                    std::string_view extraOptions)
{
    const std::string options = "-DICP_WG=" + std::to_string(workGroupSize) + " " + std::string(extraOptions);
    return gpu::buildProgram(context, device, "the ICP reduction",
                             {kernels::common_cl, kernels::icp_layout_h, kernels::icp_cl}, options);
}

cl::Program Icp::buildProgram(const cl::Context& context, const cl::Device& device, std::string_view extraOptions,
                              int maxWorkGroupSize)
try {
    if (maxWorkGroupSize < kMinWorkGroupSize)
        throw std::invalid_argument("Icp: the reduction needs work-groups of at least " +
                                    std::to_string(kMinWorkGroupSize) + " work-items");
    cl::Program program;
    const std::optional<int> selected = detail::selectWorkGroupSize(
        maxWorkGroupSize, [&device](int size) { return deviceSupports(device, size); },
        [&](int size) {
            program = detail::buildIcpProgram(context, device, size, extraOptions);
            return compiledLimit(program, device);
        });
    if (!selected)
        throw gpu::Error(device.getInfo<CL_DEVICE_NAME>() + " cannot run the ICP reduction in work-groups of " +
                             std::to_string(kMinWorkGroupSize) + " to " + std::to_string(maxWorkGroupSize) +
                             " work-items",
                         CL_INVALID_WORK_GROUP_SIZE);
    return program; // built for the selected size, the last one built
} catch (const cl::Error& error) {
    gpu::rethrow("building the ICP reduction", error);
}

int Icp::workGroupSize(const cl::Program& program, const cl::Device& device)
try {
    return compiledWorkGroupSize(program, device);
} catch (const cl::Error& error) {
    gpu::rethrow("querying the work-group size of the ICP reduction", error);
}

Icp::Icp(const cl::Context& context, cl::CommandQueue queue, const cl::Program& program, const Intrinsics& intrinsics,
         const IcpSettings& settings, int models)
try : queue_(std::move(queue)),
      intrinsics_(validated(intrinsics)),
      settings_(validated(settings)),
      start_(program, "icp_start"),
      reduce_(program, kReduceKernel),
      solve_(program, kSolveKernel),
      workGroupSize_(compiledWorkGroupSize(program, queue_.getInfo<CL_QUEUE_DEVICE>())),
      models_(validatedImages(intrinsics, models)),
      partialSums_(gpu::createBuffer(
          context, CL_MEM_READ_WRITE | CL_MEM_HOST_NO_ACCESS,
          sizeof(float) * ICP_LAYOUT_SIZE * static_cast<std::size_t>(models) *
              static_cast<std::size_t>(reductionGroups(intrinsics.width * intrinsics.height, workGroupSize_)),
          "the partial sums of the ICP")),
      // In host-visible memory: a read from device memory goes through a staging copy, which cost
      // about 0.1 ms on an AMD iGPU.
      states_(gpu::createBuffer(context, CL_MEM_READ_WRITE | CL_MEM_HOST_READ_ONLY | CL_MEM_ALLOC_HOST_PTR,
                                sizeof(IcpState) * static_cast<std::size_t>(models), "the state of the ICP")) {
} catch (const cl::Error& error) {
    gpu::rethrow("setting up the ICP", error);
}

IcpResult Icp::track(const VertexNormalPyramid& current, const VertexNormalPyramid& model,
                     const Eigen::Isometry3d& initialGuess, std::vector<cl::Event>* events)
{
    return trackAll(current, model, 1, initialGuess, events).front();
}

std::vector<IcpResult> Icp::trackAll(const VertexNormalPyramid& current, const VertexNormalPyramid& models, int count,
                                     const Eigen::Isometry3d& initialGuess, std::vector<cl::Event>* events)
{
    if (!current.fits(intrinsics_) || !models.fits(intrinsics_))
        throw std::invalid_argument("Icp: a pyramid does not match the intrinsics");
    if (count < 1 || count > models_ || count > models.images())
        throw std::invalid_argument("Icp: a frame cannot be tracked against " + std::to_string(count) + " models");
    std::vector<IcpState> states;
    try {
        detail::IcpCommands::enqueueStart(*this, initialGuess, count, events);
        for (int l = kPyramidLevels - 1; l >= 0; --l)
            detail::IcpCommands::enqueueIterations(*this, current, models, l,
                                                   settings_.iterations[static_cast<std::size_t>(l)], count, events);
        states = detail::IcpCommands::readStates(*this, count, events);
    } catch (const cl::Error& error) {
        gpu::rethrow("tracking the camera with the ICP", error);
    }
    std::vector<IcpResult> results;
    for (const IcpState& state : states)
        results.push_back(resultOf(state, initialGuess, settings_.solver));
    return results;
}

void detail::IcpCommands::enqueueStart(Icp& icp, const Eigen::Isometry3d& initialGuess, int models,
                                       std::vector<cl::Event>* events)
{
    const cl::EnqueueArgs launch(icp.queue_, cl::NDRange(static_cast<std::size_t>(models)));
    gpu::record(events, icp.start_(launch, gpu::toFloat16(initialGuess), icp.states_));
}

void detail::IcpCommands::enqueueIterations(Icp& icp, const VertexNormalPyramid& current,
                                            const VertexNormalPyramid& model, int level, int iterations, int models,
                                            std::vector<cl::Event>* events)
{
    const Intrinsics intrinsics = icp.intrinsics_.level(level);
    const VertexNormalPyramid::Level& currentMaps = current.level(level);
    const VertexNormalPyramid::Level& modelMaps = model.level(level);
    const IcpSettings& settings = icp.settings_;
    const auto workGroupSize = static_cast<std::size_t>(icp.workGroupSize_);
    const auto groups =
        static_cast<std::size_t>(reductionGroups(intrinsics.width * intrinsics.height, icp.workGroupSize_));
    const float minCosAngle = std::cos(settings.maxAngleDeg * std::numbers::pi_v<float> / 180.f);
    // Rounded up, so that the number does not change in float: a comparison with a count of inliers
    // gives the same result (exact for levels of up to 2^24 pixels, like the counts themselves)
    const double minInliers =
        std::ceil(requiredInliers(settings.solver, std::int64_t{intrinsics.width} * intrinsics.height));

    // One of each for all iterations: they hold copies of the queue, and the release of a copy flushes
    // the queue (clReleaseCommandQueue). A flush per launch made the ICP on an AMD iGPU 1.4 to 2 times
    // slower; the one at the end of the level lets the device start on it while the host enqueues the
    // next one.
    const auto launches = static_cast<std::size_t>(models);
    const cl::EnqueueArgs reduction(icp.queue_, cl::NDRange(groups * workGroupSize, launches),
                                    cl::NDRange(workGroupSize, 1));
    const cl::EnqueueArgs solution(icp.queue_, cl::NDRange(workGroupSize, launches), cl::NDRange(workGroupSize, 1));
    for (int i = 0; i < iterations; ++i) {
        gpu::record(events,
                    icp.reduce_(reduction, currentMaps.vertices, currentMaps.normals, modelMaps.vertices,
                                modelMaps.normals, static_cast<cl_uint>(intrinsics.width),
                                static_cast<cl_uint>(intrinsics.height), gpu::toFloat4(intrinsics),
                                settings.maxDistance, minCosAngle, level, icp.states_, icp.partialSums_));
        gpu::record(events, icp.solve_(solution, icp.partialSums_, static_cast<cl_uint>(groups), level,
                                       static_cast<float>(minInliers),
                                       static_cast<float>(settings.solver.degeneracyThreshold),
                                       static_cast<float>(settings.minUpdate), icp.states_));
    }
}

std::vector<IcpState> detail::IcpCommands::readStates(const Icp& icp, int models, std::vector<cl::Event>* events)
{
    std::vector<IcpState> states(static_cast<std::size_t>(models));
    cl::Event download;
    icp.queue_.enqueueReadBuffer(icp.states_, CL_TRUE, 0, states.size() * sizeof(IcpState), states.data(), nullptr,
                                 &download);
    gpu::record(events, download);
    return states;
}

} // namespace kinfu
