#include "kinfu/surface_measurement.hpp"

#include <cmath>
#include <stdexcept>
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
namespace {

const SurfaceMeasurementSettings& validated(const SurfaceMeasurementSettings& settings)
{
    const auto positiveAndFinite = [](float value) { return value > 0.f && std::isfinite(value); };
    if (!positiveAndFinite(settings.depthTruncation) || !positiveAndFinite(settings.derivativeTruncation))
        throw std::invalid_argument("SurfaceMeasurement: the truncations must be positive and finite");
    return settings;
}

} // namespace

cl::Program SurfaceMeasurement::buildProgram(const cl::Context& context, const cl::Device& device,
                                             std::string_view extraOptions)
{
    return gpu::buildProgram(context, device, "the surface measurement",
                             {kernels::common_cl, kernels::vertex_map_cl, kernels::normal_map_cl}, extraOptions);
}

SurfaceMeasurement::SurfaceMeasurement(const cl::Context& context, cl::CommandQueue queue, const cl::Program& program,
                                       const Intrinsics& intrinsics, const SurfaceMeasurementSettings& settings)
try : queue_(std::move(queue)),
      intrinsics_(validated(intrinsics)),
      settings_(validated(settings)),
      inverseCameraMatrix_(gpu::toFloat16(Eigen::Matrix3f(cameraMatrix(intrinsics).inverse()))),
      vertexMap_(program, "vertex_map"),
      normalMap_(program, "normal_map"),
      vertices_(gpu::createBuffer(context, CL_MEM_READ_WRITE, 3 * sizeof(float) * pixelCount(intrinsics),
                                  "the vertex map")),
      normals_(gpu::createBuffer(context, CL_MEM_READ_WRITE, 3 * sizeof(float) * pixelCount(intrinsics),
                                 "the normal map")) {
    const auto device = queue_.getInfo<CL_QUEUE_DEVICE>();
    gpu::checkWorkGroup(vertexMap_.getKernel(), device);
    gpu::checkWorkGroup(normalMap_.getKernel(), device);
} catch (const cl::Error& error) {
    gpu::rethrow("setting up the surface measurement", error);
}

void SurfaceMeasurement::compute(const cl::Buffer& depth)
{
    gpu::requireSize(depth, sizeof(float) * pixelCount(intrinsics_), "the depth image");
    const auto width = static_cast<cl_uint>(intrinsics_.width);
    const auto height = static_cast<cl_uint>(intrinsics_.height);
    try {
        vertexMap_(gpu::overGrid(queue_, intrinsics_.width, intrinsics_.height), vertices_, depth,
                   inverseCameraMatrix_, settings_.depthTruncation, width, height);
        normalMap_(gpu::overGrid(queue_, intrinsics_.width, intrinsics_.height), normals_, vertices_,
                   settings_.derivativeTruncation, width, height);
    } catch (const cl::Error& error) {
        gpu::rethrow("computing the vertex and normal maps", error);
    }
}

} // namespace kinfu
