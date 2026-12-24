#include "tracking_environment.hpp"

#include <algorithm>
#include <iostream>
#include <span>
#include <stdexcept>

#include "icp_program.hpp"
#include "kinfu/gpu/buffer.hpp"

namespace kinfu::test {
namespace {

TrackingEnvironment createEnvironment()
{
    const OpenclEnvironment& opencl = openclEnvironment();
    const TrackingEnvironment environment{opencl.device.device(), opencl.device.context(), opencl.device.queue(),
                                          opencl.programs.preprocessing, opencl.programs.icp};
    std::cout << "ICP work-group size " << Icp::workGroupSize(environment.icp, environment.device) << std::endl;
    return environment;
}

} // namespace

const TrackingEnvironment& trackingEnvironment()
{
    static const TrackingEnvironment environment = createEnvironment();
    return environment;
}

void upload(const cl::CommandQueue& queue, const VertexNormalPyramid::Level& level, const HostMaps& maps)
{
    if (maps.width != level.width || maps.height != level.height)
        throw std::invalid_argument("upload: maps do not match the pyramid level");
    gpu::upload(queue, level.vertices, std::span<const float>(maps.vertices));
    gpu::upload(queue, level.normals, std::span<const float>(maps.normals));
}

HostMaps download(const cl::CommandQueue& queue, const VertexNormalPyramid::Level& level)
{
    HostMaps maps(level.width, level.height);
    gpu::download(queue, level.vertices, std::span<float>(maps.vertices));
    gpu::download(queue, level.normals, std::span<float>(maps.normals));
    return maps;
}

IcpState iterateOnce(Icp& icp, const VertexNormalPyramid& current, const VertexNormalPyramid& model, int level,
                     const Eigen::Isometry3d& T_prev_camera)
{
    detail::IcpCommands::enqueueStart(icp, T_prev_camera, 1);
    detail::IcpCommands::enqueueIterations(icp, current, model, level, 1, 1);
    return detail::IcpCommands::readState(icp);
}

IcpSums sumsOf(const IcpState& state)
{
    IcpSums sums{};
    std::ranges::copy(state.sums, sums.begin());
    return sums;
}

Eigen::Isometry3d poseOf(const IcpState& state)
{
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    for (Eigen::Index row = 0; row < 3; ++row)
        for (Eigen::Index column = 0; column < 4; ++column)
            pose(row, column) = state.pose[4 * row + column];
    return pose;
}

} // namespace kinfu::test
