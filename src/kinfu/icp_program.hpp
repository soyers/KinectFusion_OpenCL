#pragma once

#include <concepts>
#include <optional>
#include <string_view>
#include <utility>

#include <CL/opencl.hpp>

#include "icp_solver.hpp"
#include "kinfu/icp.hpp"

namespace kinfu::detail {

// The reduction of the normal equations of one ICP iteration, the part of Icp that runs on the device
// (kernels/icp.cl): the sums of the per-pixel contributions on level (0 to kPyramidLevels - 1) at the
// pose T_prev_camera, added up in double. Deterministic: the work distribution depends on the problem
// size only. If events is given, the events of all enqueued commands are appended (for profiling).
// Throws std::invalid_argument for another level or a pyramid that does not match the intrinsics of
// the Icp. A friend of Icp, which tracks with it and which the tests of the kernel call directly.
struct IcpReduction {
    [[nodiscard]] static IcpSums run(Icp& icp, const VertexNormalPyramid& current, const VertexNormalPyramid& model,
                                     int level, const Eigen::Isometry3d& T_prev_camera,
                                     std::vector<cl::Event>* events = nullptr);
};

// The choice of the reduction's work-group size ICP_WG in Icp::buildProgram, apart from OpenCL so
// that it can be tested without a device. Tries the powers of two from Icp::kMaxWorkGroupSize down
// to Icp::kMinWorkGroupSize and skips those above maxWorkGroupSize or beyond the device's limits
// (deviceSupports(size) is false). For the others, buildAndQueryKernelLimit(size) builds the
// program with ICP_WG = size and returns the number of work-items its compiled kernel supports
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

// Builds the program of the reduction with ICP_WG = workGroupSize, whether or not the device
// supports it, and extraOptions appended to the build options.
[[nodiscard]] cl::Program buildIcpProgram(const cl::Context& context, const cl::Device& device, int workGroupSize,
                                          std::string_view extraOptions);

} // namespace kinfu::detail
