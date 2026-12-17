#include "kinfu/raycaster.hpp"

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

cl::Program Raycaster::buildProgram(const cl::Context& context, const cl::Device& device,
                                    std::string_view extraOptions)
{
    return gpu::buildProgram(context, device, "the raycaster", {kernels::common_cl, kernels::raycast_volume_cl},
                             extraOptions);
}

Raycaster::Raycaster(const cl::Context& context, cl::CommandQueue queue, const cl::Program& program,
                     const Intrinsics& intrinsics)
try : queue_(std::move(queue)),
      intrinsics_(validated(intrinsics)),
      inverseCameraMatrix_(gpu::toFloat16(Eigen::Matrix3f(cameraMatrix(intrinsics).inverse()))),
      raycast_(program, "raycast_volume"),
      vertices_(gpu::createBuffer(context, CL_MEM_READ_WRITE, 3 * sizeof(float) * pixelCount(intrinsics),
                                  "the raycast vertex map")),
      normals_(gpu::createBuffer(context, CL_MEM_READ_WRITE, 3 * sizeof(float) * pixelCount(intrinsics),
                                 "the raycast normal map")),
      depth_(gpu::createBuffer(context, CL_MEM_READ_WRITE, sizeof(float) * pixelCount(intrinsics),
                               "the raycast depth map")),
      colors_(gpu::createBuffer(context, CL_MEM_READ_WRITE, 3 * sizeof(float) * pixelCount(intrinsics),
                                "the raycast color map")) {
    gpu::checkWorkGroup(raycast_.getKernel(), queue_.getInfo<CL_QUEUE_DEVICE>());
} catch (const cl::Error& error) {
    gpu::rethrow("setting up the raycaster", error);
}

void Raycaster::raycast(const TsdfVolume& volume, const Eigen::Matrix4f& T_volume_camera)
try {
    const TsdfSettings& settings = volume.settings();
    raycast_(gpu::overGrid(queue_, intrinsics_.width, intrinsics_.height), vertices_, normals_, depth_, colors_,
             volume.colors(), volume.values(), inverseCameraMatrix_, gpu::toFloat16(T_volume_camera),
             gpu::toFloat16(Eigen::Matrix4f(T_volume_camera.inverse())), static_cast<cl_uint>(intrinsics_.width),
             static_cast<cl_uint>(intrinsics_.height), static_cast<cl_uint>(settings.resolution), settings.size);
} catch (const cl::Error& error) {
    gpu::rethrow("raycasting the TSDF volume", error);
}

} // namespace kinfu
