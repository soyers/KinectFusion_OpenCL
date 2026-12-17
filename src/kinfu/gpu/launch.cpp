#include "gpu/launch.hpp"

#include <string>
#include <vector>

#include "kinfu/gpu/error.hpp"

namespace kinfu::gpu {
namespace {

std::size_t roundUp(int size, std::size_t multiple)
{
    return (static_cast<std::size_t>(size) + multiple - 1) / multiple * multiple;
}

} // namespace

cl::EnqueueArgs overGrid(cl::CommandQueue& queue, int width, int height)
{
    return cl::EnqueueArgs(queue, cl::NDRange(roundUp(width, kWorkGroupWidth), roundUp(height, kWorkGroupHeight)),
                           cl::NDRange(kWorkGroupWidth, kWorkGroupHeight));
}

cl::EnqueueArgs overVolume(cl::CommandQueue& queue, int resolution)
{
    return cl::EnqueueArgs(queue,
                           cl::NDRange(roundUp(resolution, kWorkGroupWidth), roundUp(resolution, kWorkGroupHeight),
                                       static_cast<std::size_t>(resolution)),
                           cl::NDRange(kWorkGroupWidth, kWorkGroupHeight, 1));
}

void checkWorkGroup(const cl::Kernel& kernel, const cl::Device& device)
{
    const auto required = kernel.getWorkGroupInfo<CL_KERNEL_COMPILE_WORK_GROUP_SIZE>(device);
    if (required[0] != 0 && (required[0] != kWorkGroupWidth || required[1] != kWorkGroupHeight || required[2] != 1))
        throw Error("the kernel " + kernel.getInfo<CL_KERNEL_FUNCTION_NAME>() + " requires work-groups of " +
                        std::to_string(required[0]) + " x " + std::to_string(required[1]) + " x " +
                        std::to_string(required[2]) + ", not of " + std::to_string(kWorkGroupWidth) + " x " +
                        std::to_string(kWorkGroupHeight),
                    CL_INVALID_WORK_GROUP_SIZE);
    const std::vector<cl::size_type> maxWorkItems = device.getInfo<CL_DEVICE_MAX_WORK_ITEM_SIZES>();
    const std::size_t maxWorkGroupSize = kernel.getWorkGroupInfo<CL_KERNEL_WORK_GROUP_SIZE>(device);
    const cl_ulong localMemory = kernel.getWorkGroupInfo<CL_KERNEL_LOCAL_MEM_SIZE>(device);
    const bool fits = kWorkGroupWidth <= maxWorkItems[0] && kWorkGroupHeight <= maxWorkItems[1] &&
                      kWorkGroupWidth * kWorkGroupHeight <= maxWorkGroupSize &&
                      localMemory <= device.getInfo<CL_DEVICE_LOCAL_MEM_SIZE>();
    if (!fits)
        throw Error(device.getInfo<CL_DEVICE_NAME>() + " cannot run the kernel " +
                        kernel.getInfo<CL_KERNEL_FUNCTION_NAME>() + " in work-groups of " +
                        std::to_string(kWorkGroupWidth) + " x " + std::to_string(kWorkGroupHeight),
                    CL_INVALID_WORK_GROUP_SIZE);
}

} // namespace kinfu::gpu
