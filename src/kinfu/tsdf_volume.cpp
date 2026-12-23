#include "kinfu/tsdf_volume.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "camera.hpp"
#include "embedded_kernels.hpp"
#include "gpu/kernel_arguments.hpp"
#include "gpu/launch.hpp"
#include "gpu/program.hpp"
#include "kinfu/gpu/buffer.hpp"
#include "kinfu/gpu/error.hpp"

namespace kinfu {
namespace {

bool isPositiveAndFinite(float value)
{
    return value > 0.f && std::isfinite(value);
}

const TsdfSettings& validated(const TsdfSettings& settings)
{
    if (settings.resolution < 1 || settings.resolution > TsdfVolume::kMaxResolution)
        throw std::invalid_argument("TsdfVolume: the resolution must be in the range 1.." +
                                    std::to_string(TsdfVolume::kMaxResolution));
    if (!isPositiveAndFinite(settings.size))
        throw std::invalid_argument("TsdfVolume: the size must be positive and finite");
    if (!isPositiveAndFinite(settings.maxTruncation) || !isPositiveAndFinite(settings.minTruncation))
        throw std::invalid_argument("TsdfVolume: the truncations must be positive and finite");
    if (!isPositiveAndFinite(settings.maxWeight))
        throw std::invalid_argument("TsdfVolume: the maximum weight must be positive and finite");
    return settings;
}

std::size_t voxelCount(const TsdfSettings& settings)
{
    const auto resolution = static_cast<std::size_t>(settings.resolution);
    return resolution * resolution * resolution;
}

} // namespace

cl::Program TsdfVolume::buildProgram(const cl::Context& context, const cl::Device& device,
                                     std::string_view extraOptions)
{
    return gpu::buildProgram(context, device, "the TSDF integration",
                             {kernels::common_cl, kernels::tsdf_integration_cl}, extraOptions);
}

TsdfVolume::TsdfVolume(const cl::Context& context, cl::CommandQueue queue, const cl::Program& program,
                       const TsdfSettings& settings)
try : queue_(std::move(queue)),
      settings_(validated(settings)),
      integrate_(program, "tsdf_integration"),
      values_(gpu::createBuffer(context, CL_MEM_READ_WRITE, sizeof(float) * voxelCount(settings), "the TSDF values")),
      weights_(gpu::createBuffer(context, CL_MEM_READ_WRITE, sizeof(float) * voxelCount(settings), "the TSDF weights")),
      colors_(gpu::createBuffer(context, CL_MEM_READ_WRITE, 3 * sizeof(float) * voxelCount(settings),
                                "the TSDF colors")) {
    gpu::checkWorkGroup(integrate_.getKernel(), queue_.getInfo<CL_QUEUE_DEVICE>());
    clear();
} catch (const cl::Error& error) {
    gpu::rethrow("setting up the TSDF volume", error);
}

void TsdfVolume::clear()
{
    // Voxels that were never observed have no defined distance. The raycaster recognizes them by the
    // NaN: its surface search interpolates the observed corners of a cell only, and it computes no
    // normal where a corner is unobserved (e.g. at the border of the camera frustum).
    const std::size_t bytes = sizeof(float) * voxelCount(settings_);
    try {
        queue_.enqueueFillBuffer(values_, std::numeric_limits<float>::quiet_NaN(), 0, bytes);
        queue_.enqueueFillBuffer(weights_, 0.f, 0, bytes);
        queue_.enqueueFillBuffer(colors_, 0.f, 0, 3 * bytes);
    } catch (const cl::Error& error) {
        gpu::rethrow("clearing the TSDF volume", error);
    }
}

void TsdfVolume::integrate(const cl::Buffer& depth, const cl::Buffer& colors, const Intrinsics& intrinsics,
                           const Eigen::Isometry3d& T_volume_camera)
{
    gpu::requireSize(depth, sizeof(float) * pixelCount(validated(intrinsics)), "the depth image");
    gpu::requireSize(colors, 3 * sizeof(float) * pixelCount(intrinsics), "the color image");
    const auto resolution = static_cast<cl_uint>(settings_.resolution);
    try {
        integrate_(gpu::overVolume(queue_, settings_.resolution), values_, weights_, colors_, depth,
                   colors, gpu::toFloat16(cameraMatrix(intrinsics)), gpu::toFloat16(T_volume_camera.inverse()),
                   settings_.maxTruncation, settings_.minTruncation, settings_.maxWeight,
                   static_cast<cl_uint>(intrinsics.width), static_cast<cl_uint>(intrinsics.height), resolution,
                   settings_.size);
    } catch (const cl::Error& error) {
        gpu::rethrow("integrating a frame into the TSDF volume", error);
    }
}

} // namespace kinfu
