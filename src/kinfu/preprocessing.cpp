#include "kinfu/preprocessing.hpp"

#include <cmath>
#include <cstddef>
#include <numbers>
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

constexpr float kSpatialFactor = 1.f / (2.f * kBilateralSigmaSpatial * kBilateralSigmaSpatial);
constexpr float kRangeFactor = 1.f / (2.f * kBilateralSigmaRange * kBilateralSigmaRange);
constexpr float kNoiseFactor = 3.f * kDepthNoiseCoefficient;

cl_uint toUint(int size)
{
    return static_cast<cl_uint>(size);
}

} // namespace

cl::Program Preprocessing::buildProgram(const cl::Context& context, const cl::Device& device,
                                        std::string_view extraOptions)
{
    const std::string options = "-DBILATERAL_RADIUS=" + std::to_string(kBilateralRadius) +
                                " -DIMAGE_WG_WIDTH=" + std::to_string(gpu::kWorkGroupWidth) +
                                " -DIMAGE_WG_HEIGHT=" + std::to_string(gpu::kWorkGroupHeight) + " " +
                                std::string(extraOptions);
    return gpu::buildProgram(context, device, "the preprocessing", {kernels::common_cl, kernels::preprocessing_cl},
                             options);
}

Preprocessing::Preprocessing(const cl::Context& context, cl::CommandQueue queue, const cl::Program& program,
                             const Intrinsics& intrinsics)
try : queue_(std::move(queue)),
      intrinsics_(validatedForPyramid(intrinsics)),
      bilateralFilter_(program, "bilateral_filter"),
      depthPyramidDown_(program, "depth_pyramid_down"),
      vertexNormalMap_(program, "vertex_normal_map"),
      modelPyramidDown_(program, "model_pyramid_down") {
    const cl::Device device = queue_.getInfo<CL_QUEUE_DEVICE>();
    for (const cl::Kernel& kernel : {bilateralFilter_.getKernel(), depthPyramidDown_.getKernel(),
                                     vertexNormalMap_.getKernel(), modelPyramidDown_.getKernel()})
        gpu::checkWorkGroup(kernel, device);
    for (int l = 0; l < kPyramidLevels; ++l)
        filtered_[static_cast<std::size_t>(l)] =
            gpu::createBuffer(context, CL_MEM_READ_WRITE, sizeof(float) * pixelCount(intrinsics.level(l)),
                              "a level of the filtered depth pyramid");
} catch (const cl::Error& error) {
    gpu::rethrow("setting up the preprocessing", error);
}

void Preprocessing::computeCurrent(const cl::Buffer& depth, VertexNormalPyramid& current,
                                   std::vector<cl::Event>* events)
{
    gpu::requireSize(depth, sizeof(float) * pixelCount(intrinsics_), "the depth of the current frame");
    if (!current.fits(intrinsics_))
        throw std::invalid_argument("Preprocessing: the pyramid does not match the intrinsics");

    const float maxSlope = std::tan(kMaxSurfaceSlopeDeg * std::numbers::pi_v<float> / 180.f);
    try {
        const int width = intrinsics_.width;
        const int height = intrinsics_.height;
        gpu::record(events, bilateralFilter_(gpu::overGrid(queue_, width, height), depth, filtered_[0], toUint(width),
                                             toUint(height), kSpatialFactor, kRangeFactor));
        for (int l = 1; l < kPyramidLevels; ++l) {
            const Intrinsics fine = intrinsics_.level(l - 1);
            const Intrinsics coarse = intrinsics_.level(l);
            const auto index = static_cast<std::size_t>(l);
            gpu::record(events, depthPyramidDown_(gpu::overGrid(queue_, coarse.width, coarse.height),
                                                  filtered_[index - 1], filtered_[index], toUint(fine.width),
                                                  toUint(fine.height), toUint(coarse.width), toUint(coarse.height),
                                                  kPyramidDepthBand));
        }

        for (int l = 0; l < kPyramidLevels; ++l) {
            const Intrinsics level = intrinsics_.level(l);
            const VertexNormalPyramid::Level& maps = current.level(l);
            gpu::record(events,
                        vertexNormalMap_(gpu::overGrid(queue_, level.width, level.height),
                                         filtered_[static_cast<std::size_t>(l)], maps.vertices, maps.normals,
                                         toUint(level.width), toUint(level.height), gpu::toFloat4(level),
                                         cl_float2{{maxSlope / level.fx, maxSlope / level.fy}}, kNoiseFactor));
        }
    } catch (const cl::Error& error) {
        gpu::rethrow("preprocessing the current frame", error);
    }
}

void Preprocessing::computeModel(VertexNormalPyramid& model, int images, std::vector<cl::Event>* events)
{
    if (!model.fits(intrinsics_))
        throw std::invalid_argument("Preprocessing: the pyramid does not match the intrinsics");
    if (images < 1 || images > model.images())
        throw std::invalid_argument("Preprocessing: a pyramid of " + std::to_string(model.images()) +
                                    " images does not have the first " + std::to_string(images));
    try {
        for (int l = 1; l < kPyramidLevels; ++l) {
            const VertexNormalPyramid::Level& fine = model.level(l - 1);
            const VertexNormalPyramid::Level& coarse = model.level(l);
            gpu::record(events, modelPyramidDown_(gpu::overGrid(queue_, coarse.width, coarse.height, images),
                                                  fine.vertices, fine.normals, coarse.vertices, coarse.normals,
                                                  toUint(fine.width), toUint(fine.height), toUint(coarse.width),
                                                  toUint(coarse.height), kPyramidDepthBand));
        }
    } catch (const cl::Error& error) {
        gpu::rethrow("preprocessing the model", error);
    }
}

} // namespace kinfu
