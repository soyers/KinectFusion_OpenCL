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
#include "icp_solver.hpp"
#include "kernels/icp_layout.h"
#include "kinfu/gpu/buffer.hpp"
#include "kinfu/gpu/error.hpp"
#include "se3.hpp"

namespace kinfu {
namespace {

constexpr const char* kKernelName = "icp_reduce";

// The kernel writes the ICP_LAYOUT_SIZE sums of a work-group with one work-item each.
static_assert(Icp::kMinWorkGroupSize >= static_cast<int>(kIcpLayoutSize));

// Work-groups of the reduction of a level: about 8 pixels per work-item, at most 256 groups.
// Enough parallelism for an integrated GPU while the host adds up only a few thousand partial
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
           kIcpLayoutSize * ICP_LOCAL_SUMS(workItems) * sizeof(float) <= device.getInfo<CL_DEVICE_LOCAL_MEM_SIZE>();
}

// The work-group size the compiled reduction kernel requires (ICP_WG), checked against the
// assumptions of the reduction and the limit of the compiled kernel on the device.
int compiledWorkGroupSize(const cl::Kernel& kernel, const cl::Device& device)
{
    const std::size_t size = kernel.getWorkGroupInfo<CL_KERNEL_COMPILE_WORK_GROUP_SIZE>(device)[0];
    if (size < kIcpLayoutSize || (size & (size - 1)) != 0)
        throw std::invalid_argument("Icp: ICP_WG must be a power of two of at least " +
                                    std::to_string(kIcpLayoutSize));
    if (size > kernel.getWorkGroupInfo<CL_KERNEL_WORK_GROUP_SIZE>(device))
        throw std::invalid_argument("Icp: the program was built with ICP_WG=" + std::to_string(size) +
                                    ", which the compiled kernel does not support on " +
                                    device.getInfo<CL_DEVICE_NAME>() + "; build it with Icp::buildProgram");
    return static_cast<int>(size);
}

// The rules of the solver; every test is written so that NaN fails it
void validate(const IcpSolverSettings& solver)
{
    if (!(solver.degeneracyThreshold >= 0. && solver.degeneracyThreshold < 1.))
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
            return cl::Kernel(program, kKernelName).getWorkGroupInfo<CL_KERNEL_WORK_GROUP_SIZE>(device);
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
    return compiledWorkGroupSize(cl::Kernel(program, kKernelName), device);
} catch (const cl::Error& error) {
    gpu::rethrow("querying the work-group size of the ICP reduction", error);
}

Icp::Icp(const cl::Context& context, cl::CommandQueue queue, const cl::Program& program, const Intrinsics& intrinsics,
         const IcpSettings& settings)
try : queue_(std::move(queue)),
      intrinsics_(validated(intrinsics)),
      settings_(validated(settings)),
      reduce_(program, kKernelName),
      workGroupSize_(compiledWorkGroupSize(reduce_.getKernel(), queue_.getInfo<CL_QUEUE_DEVICE>())),
      hostPartialSums_(kIcpLayoutSize * static_cast<std::size_t>(
                                            reductionGroups(intrinsics.width * intrinsics.height, workGroupSize_))),
      // The host reads the partial sums after every iteration, so they live in host-visible
      // memory: a read from device memory goes through a staging copy instead, which cost
      // about 0.1 ms per iteration on an AMD iGPU.
      partialSums_(gpu::createBuffer(context, CL_MEM_WRITE_ONLY | CL_MEM_HOST_READ_ONLY | CL_MEM_ALLOC_HOST_PTR,
                                     sizeof(float) * hostPartialSums_.size(), "the partial sums of the ICP")) {
} catch (const cl::Error& error) {
    gpu::rethrow("setting up the ICP", error);
}

IcpResult Icp::track(const VertexNormalPyramid& current, const VertexNormalPyramid& model,
                     const Eigen::Isometry3d& initialGuess, std::vector<cl::Event>* events)
{
    const IcpSolver solver(settings_.solver);
    Eigen::Isometry3d pose = initialGuess;
    IcpStatistics statistics;
    IcpSystem system{};
    for (int l = kPyramidLevels - 1; l >= 0; --l) {
        const Intrinsics level = intrinsics_.level(l);
        const auto index = static_cast<std::size_t>(l);
        for (int i = 0; i < settings_.iterations[index]; ++i) {
            system = IcpSystem::fromSums(detail::IcpReduction::run(*this, current, model, l, pose, events));
            const IcpStep step = solver.solve(system, std::int64_t{level.width} * level.height);
            statistics.iterations[index] = i + 1;
            statistics.inliers = static_cast<std::int64_t>(std::llround(system.inliers));
            statistics.validPoints = static_cast<std::int64_t>(std::llround(system.validPoints));
            statistics.rmse = system.inliers > 0. ? std::sqrt(system.squaredResidualSum / system.inliers) : 0.;
            statistics.minEigenvalueRatio = step.minEigenvalueRatio;
            statistics.constrainedDirections = step.constrainedDirections;
            if (step.status != TrackingStatus::Ok)
                return {step.status, initialGuess, statistics};
            pose = applyIncrement(step.x, pose);
            if (step.displacement < settings_.minUpdate) {
                statistics.converged = l == 0;
                break;
            }
        }
    }
    // system is from the last iteration on level 0, which always runs, reduced at the pose before its
    // update: the motion rule judges the final pose, the inlier rule the last reduction.
    const TrackingStatus status = checkPlausibility(settings_.solver, pose, system.inliers, system.validPoints);
    return {status, status == TrackingStatus::Ok ? pose : initialGuess, statistics};
}

IcpSums detail::IcpReduction::run(Icp& icp, const VertexNormalPyramid& current, const VertexNormalPyramid& model,
                                  int level, const Eigen::Isometry3d& T_prev_camera, std::vector<cl::Event>* events)
{
    if (level < 0 || level >= kPyramidLevels)
        throw std::invalid_argument("Icp: no pyramid level " + std::to_string(level));
    if (!current.fits(icp.intrinsics_) || !model.fits(icp.intrinsics_))
        throw std::invalid_argument("Icp: a pyramid does not match the intrinsics");
    const Intrinsics intrinsics = icp.intrinsics_.level(level);
    const VertexNormalPyramid::Level& currentMaps = current.level(level);
    const VertexNormalPyramid::Level& modelMaps = model.level(level);
    const IcpSettings& settings = icp.settings_;
    std::vector<float>& hostPartialSums = icp.hostPartialSums_;
    const auto workGroupSize = static_cast<std::size_t>(icp.workGroupSize_);
    const auto groups =
        static_cast<std::size_t>(reductionGroups(intrinsics.width * intrinsics.height, icp.workGroupSize_));
    const float minCosAngle = std::cos(settings.maxAngleDeg * std::numbers::pi_v<float> / 180.f);
    const std::size_t count = kIcpLayoutSize * groups;
    try {
        const cl::EnqueueArgs launch(icp.queue_, cl::NDRange(groups * workGroupSize), cl::NDRange(workGroupSize));
        gpu::record(events, icp.reduce_(launch, currentMaps.vertices, currentMaps.normals, modelMaps.vertices,
                                        modelMaps.normals, static_cast<cl_uint>(intrinsics.width),
                                        static_cast<cl_uint>(intrinsics.height), gpu::toFloat16(T_prev_camera),
                                        gpu::toFloat4(intrinsics), settings.maxDistance, minCosAngle,
                                        icp.partialSums_));
        cl::Event download;
        icp.queue_.enqueueReadBuffer(icp.partialSums_, CL_TRUE, 0, sizeof(float) * count, hostPartialSums.data(),
                                     nullptr, &download);
        gpu::record(events, download);
    } catch (const cl::Error& error) {
        gpu::rethrow("reducing the normal equations of the ICP", error);
    }

    IcpSums sums{};
    for (std::size_t i = 0; i < count; ++i)
        sums[i % kIcpLayoutSize] += hostPartialSums[i];
    return sums;
}

} // namespace kinfu
