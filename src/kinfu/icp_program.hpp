#pragma once

#include <concepts>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include <CL/opencl.hpp>

#include "kernels/icp_layout.h"
#include "kinfu/icp.hpp"

namespace kinfu::detail {

// The commands that Icp::trackAll enqueues (kernels/icp.cl), for the first models images of the pyramid of the
// model: the start at a pose, then count iterations at a time on a level (0 to kPyramidLevels - 1) of pyramids
// that match the intrinsics of the Icp, then the only command that the host waits for, the read of the states
// after the last iteration that ran. If events is given, the event of every command is appended (for
// profiling). Deterministic: the work distribution depends on the problem size only. A friend of Icp, which
// tracks with them and whose tests run single iterations. They throw the exceptions of the OpenCL bindings.
struct IcpCommands {
    static void enqueueStart(Icp& icp, const Eigen::Isometry3d& initialGuess, std::vector<cl::Event>* events = nullptr,
                             int models = 1);
    static void enqueueIterations(Icp& icp, const VertexNormalPyramid& current, const VertexNormalPyramid& model,
                                  int level, int count, std::vector<cl::Event>* events = nullptr, int models = 1);
    [[nodiscard]] static std::vector<IcpState> readStates(const Icp& icp, int models,
                                                          std::vector<cl::Event>* events = nullptr);
    [[nodiscard]] static IcpState readState(const Icp& icp) { return readStates(icp, 1).front(); }
};

// The choice of the work-group size of the reductions ICP_WG in Icp::buildProgram, apart from OpenCL so
// that it can be tested without a device. Tries the powers of two from Icp::kMaxWorkGroupSize down
// to Icp::kMinWorkGroupSize and skips those above maxWorkGroupSize or beyond the device's limits
// (deviceSupports(size) is false). For the others, buildAndQueryKernelLimit(size) builds the
// program with ICP_WG = size and returns the number of work-items its compiled kernels support
// (CL_KERNEL_WORK_GROUP_SIZE). Returns the first size that the compiled kernel supports, which is
// the last size built, and nothing if there is none.
[[nodiscard]] std::optional<int> selectWorkGroupSize(int maxWorkGroupSize, std::predicate<int> auto deviceSupports,
                                                     std::invocable<int> auto buildAndQueryKernelLimit)
{
    for (int size = Icp::kMaxWorkGroupSize; size >= Icp::kMinWorkGroupSize; size /= 2) {
        if (size <= maxWorkGroupSize && deviceSupports(size) &&
            std::cmp_less_equal(size, buildAndQueryKernelLimit(size)))
            return size;
    }
    return std::nullopt;
}

// Builds the program of the ICP with ICP_WG = workGroupSize, whether or not the device
// supports it, and extraOptions appended to the build options.
[[nodiscard]] cl::Program buildIcpProgram(const cl::Context& context, const cl::Device& device, int workGroupSize,
                                          std::string_view extraOptions);

} // namespace kinfu::detail
