#pragma once

#include <cstddef>
#include <vector>

#include <CL/opencl.hpp>

namespace kinfu::gpu {

// Work-group of the kernels: 16 x 8 pixels of an image or voxels of an x-y slice of the volume, 128
// work-items, two 64-wide wavefronts on AMD GPUs.
inline constexpr std::size_t kWorkGroupWidth = 16;
inline constexpr std::size_t kWorkGroupHeight = 8;

// Launch configuration of a kernel with one work-item per element of a width x height grid, in
// work-groups of kWorkGroupWidth x kWorkGroupHeight: the global size is rounded up to whole
// work-groups, the kernel skips the work-items outside of the grid. For images grids at once, the third
// dimension counts them.
[[nodiscard]] cl::EnqueueArgs overGrid(cl::CommandQueue& queue, int width, int height, int images = 1);

// Launch configuration of a kernel with one work-item per voxel of a resolution^3 volume, in
// work-groups of kWorkGroupWidth x kWorkGroupHeight x 1.
[[nodiscard]] cl::EnqueueArgs overVolume(cl::CommandQueue& queue, int resolution);

// Throws gpu::Error with CL_INVALID_WORK_GROUP_SIZE unless device can run kernel in work-groups of
// kWorkGroupWidth x kWorkGroupHeight: within the work-item limits of the device, the limit of the
// compiled kernel (CL_KERNEL_WORK_GROUP_SIZE, which its register usage lowers) and with the local
// memory it needs. A kernel that requires a work-group size (reqd_work_group_size, e.g. for a tile
// in local memory) must require kWorkGroupWidth x kWorkGroupHeight x 1.
void checkWorkGroup(const cl::Kernel& kernel, const cl::Device& device);

// Appends the event of an enqueued command if the caller collects events (for profiling).
inline void record(std::vector<cl::Event>* events, const cl::Event& event)
{
    if (events != nullptr)
        events->push_back(event);
}

} // namespace kinfu::gpu
