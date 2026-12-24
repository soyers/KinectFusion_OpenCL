#include "kinfu/raycaster.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

#include <Eigen/LU>

#include "camera.hpp"
#include "embedded_kernels.hpp"
#include "gpu/kernel_arguments.hpp"
#include "gpu/launch.hpp"
#include "gpu/program.hpp"
#include "kinfu/gpu/buffer.hpp"
#include "kinfu/gpu/error.hpp"

namespace kinfu {

void Raycaster::checkSteps(const Intrinsics& intrinsics, int resolution)
{
    // The bound of raycast_volume.cl, computed in float like there
    const float stepsPerPixel = std::ceil(1.7320508f * static_cast<float>(std::max(resolution, 0))) + 1.f;
    const std::uint64_t steps = static_cast<std::uint64_t>(stepsPerPixel) * pixelCount(validated(intrinsics));
    if (steps > kMaxSteps)
        throw std::invalid_argument("Raycaster: a raycast of a volume of resolution " + std::to_string(resolution) +
                                    " into an image of " + std::to_string(intrinsics.width) + " x " +
                                    std::to_string(intrinsics.height) + " pixels could take " + std::to_string(steps) +
                                    " steps, more than " + std::to_string(kMaxSteps));
}

cl::Program Raycaster::buildProgram(const cl::Context& context, const cl::Device& device,
                                    std::string_view extraOptions)
{
    return gpu::buildProgram(context, device, "the raycaster", {kernels::common_cl, kernels::raycast_volume_cl},
                             extraOptions);
}

Raycaster::Raycaster(const cl::Context& context, cl::CommandQueue queue, const cl::Program& program,
                     const Intrinsics& intrinsics, int images)
try : queue_(std::move(queue)),
      intrinsics_(validated(intrinsics)),
      images_(validatedImages(intrinsics, images)),
      inverseCameraMatrix_(gpu::toFloat16(Eigen::Matrix3f(cameraMatrix(intrinsics).inverse()))),
      raycast_(program, "raycast_volume") {
    gpu::checkWorkGroup(raycast_.getKernel(), queue_.getInfo<CL_QUEUE_DEVICE>());
    const std::size_t mapBytes = sizeof(float) * pixelCount(intrinsics) * static_cast<std::size_t>(images);
    vertices_ = gpu::createBuffer(context, CL_MEM_READ_WRITE, 3 * mapBytes, "the raycast vertex map");
    normals_ = gpu::createBuffer(context, CL_MEM_READ_WRITE, 3 * mapBytes, "the raycast normal map");
    depth_ = gpu::createBuffer(context, CL_MEM_READ_WRITE, mapBytes, "the raycast depth map");
    colors_ = gpu::createBuffer(context, CL_MEM_READ_WRITE, 3 * mapBytes, "the raycast color map");
} catch (const cl::Error& error) {
    gpu::rethrow("setting up the raycaster", error);
}

void Raycaster::raycast(const TsdfVolume& volume, const Eigen::Isometry3d& T_volume_camera, int image)
try {
    if (image < 0 || image >= images_)
        throw std::invalid_argument("Raycaster: there is no image " + std::to_string(image) + " in maps of " +
                                    std::to_string(images_) + " images");
    const TsdfSettings& settings = volume.settings();
    checkSteps(intrinsics_, settings.resolution);
    raycast_(gpu::overGrid(queue_, intrinsics_.width, intrinsics_.height), vertices_, normals_, depth_, colors_,
             volume.colors(), volume.values(), inverseCameraMatrix_, gpu::toFloat16(T_volume_camera),
             gpu::toFloat16(T_volume_camera.inverse()), static_cast<cl_uint>(intrinsics_.width),
             static_cast<cl_uint>(intrinsics_.height), static_cast<cl_uint>(settings.resolution), settings.size,
             static_cast<cl_uint>(image));
} catch (const cl::Error& error) {
    gpu::rethrow("raycasting the TSDF volume", error);
}

} // namespace kinfu
