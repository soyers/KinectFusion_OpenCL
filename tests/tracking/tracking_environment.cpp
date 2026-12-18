#include "tracking_environment.hpp"

#include <iostream>
#include <span>
#include <stdexcept>

#include "kinfu/gpu/buffer.hpp"
#include "kinfu/icp.hpp"
#include "kinfu/preprocessing.hpp"

namespace kinfu::test {
namespace {

TrackingEnvironment createEnvironment()
{
    const gpu::Device& device = openclEnvironment().device;
    TrackingEnvironment environment{device.device(), device.context(), device.queue(), {}, {}};
    environment.preprocessing =
        Preprocessing::buildProgram(environment.context, environment.device, kProgramOptions);
    environment.icp = Icp::buildProgram(environment.context, environment.device, kProgramOptions);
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

} // namespace kinfu::test
